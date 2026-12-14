
# Standard library imports
import operator
import sqlite3
from typing import Annotated, Literal, TypedDict

# Third-party imports
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# imports for tools
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from ddgs import DDGS

# general imports
import requests
import os


# Checkpoint storage imports
from langgraph.checkpoint.memory import InMemorySaver, MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

# ****************************************************************************
# Environment and model
load_dotenv()
# llm = ChatGroq(model="openai/gpt-oss-20b")

llm = ChatGroq(model="openai/gpt-oss-120b")
# ============ ADD TOOLS ==========================

# create Tools functions 

@tool
def search_tool(query: str) -> str:
  """Searches the web using DuckDuckGo for current information."""
  try:
    results = DDGS().text(query, max_results=5)

    if not results:
      return "No search results found."

    return results

  except Exception as e:
    return f"Search failed: {str(e)}"


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f'https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={os.getenv('ALPHA_VANTAGE_API_KEY')}'
    
    response = requests.get(url).json()
    
    return response 


# make tools list 
tools=[get_stock_price, search_tool, calculator]

# llm with tools
llm_with_tools = llm.bind_tools(tools)

# ****************************************************************************
# Conversation state
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ****************************************************************************

# graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)  # Executes tool calls

# ****************************************************************************

# Graph construction
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node")    


# ****************************************************************************

# SQLite checkpoint storage
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

chatbot = graph.compile(checkpointer=checkpointer)

model = llm_with_tools  # Expose the model for frontend use
# ****************************************************************************

# Thread retrieval helper
def retrieve_all_threads():
    all_therads = set()
    for checkpoint in checkpointer.list(None):
        all_therads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_therads)


# ****************************************************************************

# Streaming example
# stream = chatbot.stream(
#     {"messages": [HumanMessage(content="what is receipe to make pizza")]},
#     config={"configurable": {"thread_id": "thread-1"}},
#     stream_mode="messages",
# )
# for message_chunk, metadata in stream:
#     if message_chunk.content:
#         print(message_chunk.content, end=" ", flush=True)


# Invocation example
# config = {"configurable": {"thread_id": "thread-4"}}
# response = chatbot.invoke(
#     {"messages": [HumanMessage(content="i m good wbu")]},
#     config=config,
# )
# print(response)
