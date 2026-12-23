# Standard library imports
import asyncio
from contextlib import AsyncExitStack
import os
from pathlib import Path
import sys
from typing import Annotated, TypedDict

# Third-party imports
import aiosqlite
import httpx
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool, tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import create_model

# ****************************************************************************
# Environment and model
load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")
_mcp_exit_stack: AsyncExitStack | None = None


# ****************************************************************************
# ============ MCP DIRECT CLIENT LOADER ==========================
def _json_schema_to_pydantic(name: str, schema: dict):
    """Converts an MCP tool's JSON input_schema into a Pydantic model for LangChain."""
    type_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    fields = {}
    required = set(schema.get("required", []))
    for prop_name, prop_info in schema.get("properties", {}).items():
        py_type = type_map.get(prop_info.get("type"), str)
        default = ... if prop_name in required else None
        fields[prop_name] = (py_type, default)
    return create_model(f"{name}_Input", **fields)


async def load_mcp_tools(exit_stack: AsyncExitStack) -> list[StructuredTool]:
    """Connects to stdio and HTTP MCP servers and wraps their tools as LangChain StructuredTools."""
    sessions: list[ClientSession] = []

    # 1. Connect stdio server (Math MCP Server)
    server_script = Path(__file__).resolve().parent / "Math MCP Server" / "main.py"
    stdio_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )
    stdio_read, stdio_write = await exit_stack.enter_async_context(stdio_client(stdio_params))
    arith_session = await exit_stack.enter_async_context(ClientSession(stdio_read, stdio_write))
    await arith_session.initialize()
    sessions.append(arith_session)

    # 2. Connect streamable-http server (GitHub MCP - only if GITHUB_TOKEN is set)
    github_token = os.getenv("GITHUB_TOKEN")
    if github_token:
        http_client = await exit_stack.enter_async_context(
            httpx.AsyncClient(
                headers={
                    "Authorization": f"Bearer {github_token}",
                    "X-MCP-Toolsets": "repos,issues,pull_requests",
                }
            )
        )
        http_read, http_write = await exit_stack.enter_async_context(
            streamable_http_client(
                url="https://api.githubcopilot.com/mcp/readonly",
                http_client=http_client,
            )
        )
        github_session = await exit_stack.enter_async_context(ClientSession(http_read, http_write))
        await github_session.initialize()
        sessions.append(github_session)

    # 3. Wrap all discovered MCP tools into LangChain StructuredTools
    lc_tools = []
    for session in sessions:
        tools_response = await session.list_tools()
        for mcp_tool in tools_response.tools:
            schema = (
                getattr(mcp_tool, "input_schema", None)
                or getattr(mcp_tool, "inputSchema", None)
                or {}
            )
            args_schema = _json_schema_to_pydantic(mcp_tool.name, schema)

            def _make_caller(sess: ClientSession, t_name: str):
                async def _call_tool(**kwargs):
                    result = await sess.call_tool(t_name, arguments=kwargs)
                    texts = [c.text for c in result.content if hasattr(c, "text")]
                    if texts:
                        return "\n".join(texts)
                    structured = getattr(result, "structured_content", None) or getattr(
                        result, "structuredContent", None
                    )
                    if structured is not None:
                        return str(structured)
                    return str(result.content)

                return _call_tool

            lc_tools.append(
                StructuredTool.from_function(
                    coroutine=_make_caller(session, mcp_tool.name),
                    name=mcp_tool.name,
                    description=mcp_tool.description or mcp_tool.name,
                    args_schema=args_schema,
                )
            )
    return lc_tools


# ============ LOCAL ASYNC TOOLS ==========================
@tool
async def search_tool(query: str) -> str:
    """Searches the web using DuckDuckGo for current information."""
    try:
        results = await asyncio.to_thread(
            lambda: DDGS().text(query, max_results=5)
        )
        if not results:
            return "No search results found."
        return str(results)
    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
async def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    url = (
        f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE"
        f"&symbol={symbol}&apikey={api_key}"
    )
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        return response.json()


local_tools = [get_stock_price, search_tool]


# ****************************************************************************
# Conversation state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ****************************************************************************
# Async Graph & Checkpointer Builder
async def build_chatbot(mcp_tools: list | None = None):
    """Initializes MCP tools, async SQLite checkpointer, and compiles the graph."""
    global _mcp_exit_stack

    if mcp_tools is None:
        if _mcp_exit_stack is not None:
            await _mcp_exit_stack.aclose()
        _mcp_exit_stack = AsyncExitStack()
        mcp_tools = await load_mcp_tools(_mcp_exit_stack)

    all_tools = local_tools + mcp_tools
    llm_with_tools = llm.bind_tools(all_tools)

    system_prompt = SystemMessage(
        content=(
            "You are a helpful assistant with access to local and MCP tools. "
            "Whenever the user asks for an arithmetic calculation (addition, subtraction, "
            "multiplication, or division), call the corresponding math tool "
            "(add, subtract, multiply, divide) instead of computing the answer yourself."
        )
    )

    async def chat_node(state: ChatState):
        """LLM node that may answer or request a tool call."""
        messages = [system_prompt] + state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(all_tools)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    conn = await aiosqlite.connect("chatbot.db")
    checkpointer = AsyncSqliteSaver(conn)
    await checkpointer.setup()

    chatbot = graph.compile(checkpointer=checkpointer)
    return chatbot, checkpointer, conn


# ****************************************************************************
# Async Thread Retrieval Helper
async def retrieve_all_threads(checkpointer: AsyncSqliteSaver) -> list[str]:
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


# ****************************************************************************
# Example Async Execution (Streaming & Invocation)
async def main():
    chatbot, checkpointer, conn = await build_chatbot()
    config = {"configurable": {"thread_id": "thread-1"}}

    try:
        print("Streaming response:")
        async for message_chunk, metadata in chatbot.astream(
            {"messages": [HumanMessage(content="What is 45 multiplied by 12?")]},
            config=config,
            stream_mode="messages",
        ):
            if message_chunk.content:
                print(message_chunk.content, end="", flush=True)
        print("\n")

        threads = await retrieve_all_threads(checkpointer)
        print("Active threads:", threads)

    finally:
        await conn.close()
        if _mcp_exit_stack is not None:
            await _mcp_exit_stack.aclose()


if __name__ == "__main__":
    asyncio.run(main())