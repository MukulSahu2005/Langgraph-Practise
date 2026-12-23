
# Standard library imports
import asyncio
from contextlib import AsyncExitStack
import os
from pathlib import Path
import sys
from typing import Annotated, Any, Dict, Optional, TypedDict
import tempfile

#  RAG TOOLS 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableConfig
import json
from pathlib import Path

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


# from contextvars import ContextVar

# _CURRENT_THREAD_ID: ContextVar[Optional[str]] = ContextVar("current_thread_id", default=None)

_ACTIVE_THREAD_ID: Optional[str] = None


# store the index 
STORE_DIR = Path("vector_stores")
STORE_DIR.mkdir(exist_ok=True)

# ==============================================================
# Environment and model
# ==============================================================

load_dotenv()


# ==============================================================
# LLM + EMBEDDINGS
# ==============================================================
# llm = ChatGroq(model="qwen/qwen3.8-27b")
llm = ChatGroq(model="openai/gpt-oss-20b")

embeddings  = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# manage MCP connections and ensures they are properly closed/cleaned up when you're done with them.
_mcp_exit_stack: AsyncExitStack | None = None



# ==============================================================
#  PDF retriever store (per thread)
# ==============================================================
_THREAD_VECTOR_STORES: Dict[str, Any] = {}
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, Dict[str, dict]] = {} # map ::thread_id -> {filename: meta}


def _get_retriever(thread_id: Optional[str]):
    """Fetch the retriever for a thread if available."""
    if not thread_id:
        return None
    
    tid = str(thread_id)
    if tid in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[tid]

    STORE_DIR = Path("vector_stores")
    STORE_DIR.mkdir(exist_ok=True)

    thread_dir = STORE_DIR / tid
    if (thread_dir / "index.faiss").exists():
        vs = FAISS.load_local(
            str(thread_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        _THREAD_VECTOR_STORES[tid] = vs
        _THREAD_RETRIEVERS[tid] = vs.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )
        return _THREAD_RETRIEVERS[tid]
    return None
    



# INGEST PDF 
#  1. upload pdf 
# # 2. save pdf temprorily
# 3. PyPDFLoader → Extract text
# 4. TextSplitter → Break text into chunks
# 5. Embeddings → Convert chunks into vectors
# 6. FAISS → Store vectors
# 7. Retriever → Find relevant chunks later
# 8. Save retriever using thread_id
# 9. all functions are sync -> convert into async using the new function , that converts the functions async (in diff threads) !

def _ingest_pdf_sync(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        tid = str(thread_id)
        fname = filename or os.path.basename(temp_path)


        print(thread_id)
        print(fname)

        _get_retriever(tid)
        thread_document_metadata(tid)
    
        if tid in _THREAD_VECTOR_STORES:
            _THREAD_VECTOR_STORES[tid].add_documents(chunks)
        else:
            _THREAD_VECTOR_STORES[tid]= FAISS.from_documents(chunks, embeddings)
        
        
        _THREAD_RETRIEVERS[tid] = _THREAD_VECTOR_STORES[tid].as_retriever(search_type='similarity', search_kwargs={'k':4})

        meta={
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        _THREAD_METADATA.setdefault(tid,{})[fname]=meta 


        # After creating/updating _THREAD_VECTOR_STORES[tid]:
        thread_dir = STORE_DIR / tid
        thread_dir.mkdir(exist_ok=True)
        _THREAD_VECTOR_STORES[tid].save_local(str(thread_dir))

        # Save metadata JSON alongside the index
        (thread_dir / "metadata.json").write_text(
            json.dumps(_THREAD_METADATA[tid], indent=2)
        )

        return meta
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass

async def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF asynchronously
    without blocking the event loop.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    # Run the heavy sync work in a worker thread
    return await asyncio.to_thread(_ingest_pdf_sync, file_bytes, thread_id, filename)



# ==============================================================
# MCP CLIENT LOADER
# ==============================================================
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


# ==============================================================
#  LOCAL ASYNC TOOLS => create + add in list
# ==============================================================

# 1. SIMPLE TOOLS 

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


# 2. RAG TOOLS 

@tool
async def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    """
    # thread_id = _ACTIVE_THREAD_ID.get()
    thread_id = config["configurable"]["thread_id"]
    retriever = _get_retriever(_ACTIVE_THREAD_ID)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
            "debug_thread_id": _ACTIVE_THREAD_ID,
        }

    result = await retriever.ainvoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_files": list(_THREAD_METADATA.get(str(_ACTIVE_THREAD_ID), {}).keys()),
    }


# 3. ALL TOOLS LIST
local_tools = [get_stock_price, search_tool , rag_tool]



# ==============================================================
# Conversation state
# ==============================================================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ==============================================================
# Async Graph & Checkpointer Builder
# ==============================================================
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
            "(add, subtract, multiply, divide) instead of computing the answer yourself. "
            "When the user asks questions about an uploaded PDF or document, call `rag_tool` first before answering."   
        )
    )

    async def chat_node(state: ChatState, config: RunnableConfig):
        """LLM node that may answer or request a tool call."""
        global _ACTIVE_THREAD_ID
        thread_id = config.get("configurable", {}).get("thread_id")
        _ACTIVE_THREAD_ID = str(thread_id) if thread_id else None

        docs_meta = thread_document_metadata(thread_id) if thread_id else {}

        pdf_names = list(docs_meta.keys())

        if pdf_names:
            pdf_note = (
                f"The following PDF(s) are ALREADY uploaded, indexed, and available via `rag_tool`: "
                f"{', '.join(pdf_names)}. "
                "You will NOT see the PDF text directly in this conversation—you MUST call `rag_tool` "
                "with a search query to read it. Do NOT ask the user to upload the PDF again. "
                "Call `rag_tool` ONCE with a search query, then write your final answer from the retrieved context."
            )
        else:
            pdf_note = "No PDF is currently indexed for this chat."

        dynamic_system = SystemMessage(
            content=(
                "You are a helpful assistant with access to local and MCP tools. "
                "Whenever the user asks for an arithmetic calculation (addition, subtraction, "
                "multiplication, or division), call the corresponding math tool "
                "(add, subtract, multiply, divide) instead of computing the answer yourself. "
                + pdf_note
            )
        )

        messages = [dynamic_system] + state["messages"]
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



# ==============================================================
# Async Thread Retrieval Helper
# ==============================================================
async def retrieve_all_threads(checkpointer: AsyncSqliteSaver) -> list[str]:
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)

def thread_has_document(thread_id: str) -> bool:
    # return str(thread_id) in _THREAD_RETRIEVERS
    return _get_retriever(thread_id) is not None

def thread_document_metadata(thread_id: str) -> dict:
    tid = str(thread_id)
    if tid in _THREAD_METADATA:
        return _THREAD_METADATA[tid]

    meta_path = STORE_DIR / tid / "metadata.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text())
        if isinstance(data, dict) and "filename" in data and isinstance(data["filename"], str):
            data = {data["filename"]: data}
        _THREAD_METADATA[tid] = data
        return data
    return {}

# ==============================================================
# Example Async Execution (Streaming & Invocation)
# ==============================================================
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