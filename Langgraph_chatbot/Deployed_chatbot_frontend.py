import asyncio
import threading
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

# Import from your async MCP-ready backend
from with_RAG_backend import (
  build_chatbot, 
  llm,
  retrieve_all_threads,
  thread_document_metadata,
  ingest_pdf,

)


# ====================================================================
# Key Changes Made

# Background Event Loop (@st.cache_resource): Keeps chatbot, checkpointer, and aiosqlite alive across Streamlit reruns.

# run_async() helper: Safely executes await calls (aget_state, retrieve_all_threads, llm.ainvoke) on the background loop.

# Async-to-Sync Stream Bridge: Pulls chunks from chatbot.astream() one by one so st.write_stream() and st.status() run on Streamlit's main thread without thread-context errors.

# Bug Fix in History Loading: Skips ToolMessage objects when loading thread history (preventing UnboundLocalError on role) and fixes the convo_names check.

# ====================================================================
# NEEDED VALUESS 
# ====================================================================

TOOL_LABELS = {
  "search_tool": "🔎 Web Search",
  "get_stock_price": "📈 Stock Price Lookup",
  "add": "➕ Addition",
  "subtract": "➖ Subtraction",
  "multiply": "✖️ Multiplication",
  "divide": "➗ Division",
  "rag_tool": "📄 PDF Search (RAG)",
}


# ====================================================================
# ASYNC BRIDGE (PERSISTENT LOOP) 
# ====================================================================

@st.cache_resource
def get_async_runtime():
  """Creates a single background event loop and initializes the async chatbot once."""
  loop = asyncio.new_event_loop()
  thread = threading.Thread(target=loop.run_forever, daemon=True)
  thread.start()

  # Initialize MCP tools, async SQLite checkpointer, and compiled graph
  chatbot, checkpointer, conn = asyncio.run_coroutine_threadsafe(
    build_chatbot(), loop
  ).result()

  return loop, chatbot, checkpointer, conn


loop, chatbot, checkpointer, conn = get_async_runtime()


def run_async(coro):
  """Run an async coroutine on the persistent background loop and return its result."""
  return asyncio.run_coroutine_threadsafe(coro, loop).result()


def sync_iter_async_gen(async_gen):
  """Bridge an async generator to a sync generator so Streamlit UI calls stay on the main thread."""
  agen = async_gen.__aiter__()
  while True:
    try:
      yield run_async(agen.__anext__())
    except StopAsyncIteration:
      break



# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

def generate_thread_id() -> str:
  return str(uuid.uuid4())


def add_thread_to_list(thread_id: str):
  if thread_id not in st.session_state["chat_threads"]:
    st.session_state["chat_threads"].append(thread_id)


def new_chat():
  thread_id = generate_thread_id()
  add_thread_to_list(thread_id)
  st.session_state["thread_id"] = thread_id
  st.session_state["message_history"] = []


def _extract_text(content) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    parts = []
    for block in content:
      if isinstance(block, str):
        parts.append(block)
      elif isinstance(block, dict) and block.get("type") == "text":
        parts.append(block.get("text", ""))
    return "".join(parts)
  return ""


def get_message_history_stored_in_memory(thread_id: str):
  config = {"configurable": {"thread_id": thread_id}}
  state = run_async(chatbot.aget_state(config))
  return state.values.get("messages", []) if state and state.values else []


def load_to_session_history(thread_id: str):
  st.session_state["thread_id"] = thread_id
  messages = get_message_history_stored_in_memory(thread_id)

  temp_messages = []
  for message in messages:
    if isinstance(message, HumanMessage):
      temp_messages.append({"role": "user", "content": _extract_text(message.content)})
    elif isinstance(message, AIMessage) and message.content:
      temp_messages.append({"role": "assistant", "content": _extract_text(message.content)})

  st.session_state["message_history"] = temp_messages

# def load_conversation(thread_id):
  # state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
  #   return state.values.get("messages", [])


# ====================================================================
# SESSION SETUP 
# ====================================================================

if "message_history" not in st.session_state:
  st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
  st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
  st.session_state["chat_threads"] = run_async(retrieve_all_threads(checkpointer))

if "convo_names" not in st.session_state:
  st.session_state["convo_names"] = {}

if "ingested_docs" not in st.session_state:
  st.session_state["ingested_docs"] = {}

add_thread_to_list(st.session_state["thread_id"])


thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})

# Restore PDFs from backend memory if missing in session_state
if not thread_docs:
  backend_meta = thread_document_metadata(thread_key)
  if backend_meta:
    thread_docs.update(backend_meta)

threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ====================================================================
# CONVERSATION TITLES
# ====================================================================

convo_names = st.session_state["convo_names"]

for tid in st.session_state["chat_threads"]:
  current_name = convo_names.get(tid)
  if not current_name or current_name == "Empty Conversation":
    saved_msgs = get_message_history_stored_in_memory(tid)
    if saved_msgs:
      first_msg = _extract_text(saved_msgs[0].content)
      response = run_async(
        llm.ainvoke(
          f"Give me a short conversation title (3-5 words, no quotes) for this starting message: {first_msg}"
        )
      )
      convo_names[tid] = _extract_text(response.content).strip()
    else:
      convo_names[tid] = "Empty Conversation"


# ====================================================================
# SIDEBAR UI 
# ====================================================================
st.sidebar.title("DocAgent")
st.sidebar.caption("Agentic RAG Assistant by Mukul")

if st.sidebar.button("New chat", use_container_width=True):
  new_chat()
  st.rerun()


# Show ALL indexed PDFs for the current chat
if thread_docs:
    st.sidebar.subheader(f"Indexed PDFs ({len(thread_docs)})")
    for fname, meta in thread_docs.items():
        st.sidebar.success(
            f"📄 `{meta.get('filename', fname)}` "
            f"({meta.get('chunks')} chunks from {meta.get('documents')} pages)"
        )
else:
    st.sidebar.info("No PDF indexed yet.")


# Thread-specific key resets the uploader automatically when switching chats
uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", 
type=["pdf"],key=f"pdf_uploader_{thread_key}")

if uploaded_pdf:
  if uploaded_pdf.name in thread_docs:
    st.sidebar.info(f"`{uploaded_pdf.name}` already processed for this chat.")
  else:
    with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
      summary = run_async(
          ingest_pdf(
          uploaded_pdf.getvalue(),
          thread_id=thread_key,
          filename=uploaded_pdf.name,
        )
      )
      thread_docs[uploaded_pdf.name] = summary
      status_box.update(label="✅ PDF indexed", state="complete", expanded=False)
      st.rerun()



if st.sidebar.button("🔄 Reload MCP Servers", use_container_width=True):
  st.cache_resource.clear()
  st.rerun()

with st.sidebar.expander("🔌 Active Tools (Local + MCP)", expanded=False):
  tool_node = getattr(chatbot.nodes.get("tools"), "bound", None)
  loaded_tools = getattr(tool_node, "tools_by_name", {})
  if loaded_tools:
    for t_name in loaded_tools:
      st.write(f"• {TOOL_LABELS.get(t_name, f'🔌 {t_name}')}")
  else:
    st.caption("No tools loaded.")


st.sidebar.header("My Conversations")
if not threads:
  st.sidebar.write("No past conversations yet.")
else:
  for tid in threads:
    name = st.session_state["convo_names"].get(tid) or "Empty Conversation"
    if st.sidebar.button(name, key=f"thread-{tid}", use_container_width=True):
      load_to_session_history(tid)
      st.rerun()


# ====================================================================
# ====================================================================
# MAIN LAYOUT
st.title("Agentic AI Assistant")


# ====================================================================
# 1. RENDER CHAT HISTORY
# ====================================================================
for message in st.session_state["message_history"]:
  with st.chat_message(message["role"]):
    st.markdown(message["content"])


# ====================================================================
#  2. USER INPUT & ASYNC STREAMING
# ====================================================================
CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

user_input = st.chat_input("Ask your question ..")

if user_input:
  # 1. Add and display user message
  st.session_state["message_history"].append(
    {"role": "user", "content": user_input}
  )
  with st.chat_message("user"):
    st.markdown(user_input)

  # 2. Stream tokens and graph/tool updates
  def _ai_token_stream(status):
    response_started = False

    async_stream = chatbot.astream(
      {"messages": [HumanMessage(content=user_input)]},
      config=CONFIG,
      stream_mode=["messages", "updates"],
    )

    for mode, event in sync_iter_async_gen(async_stream):
      # =================== GRAPH / NODE UPDATES ===================
      if mode == "updates":
        if "chat_node" in event:
          status.write("🧠 **LLM is processing the request...**")
          node_messages = event["chat_node"].get("messages", [])

          for node_message in node_messages:
            tool_calls = getattr(node_message, "tool_calls", [])

            if tool_calls:
              status.write("🤔 **Agent decided that a tool is required**")
              for tool_call in tool_calls:
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("args", {})
                if tool_name:
                  label = TOOL_LABELS.get(tool_name, tool_name)
                  with st.expander(f"🔧 {label} call"):
                    st.write(f"**Tool Name:** {label}")
                    st.write(f"**Arguments:** {tool_args}")
                    st.write("**Status:** Calling tool...")

            elif getattr(node_message, "content", None):
              if not response_started:
                status.write("✍️ **Generating final response...**")
                response_started = True

        if "tools" in event:
          status.write("⚙️ **Tool node is executing...**")
          tool_messages = event["tools"].get("messages", [])

          for tool_message in tool_messages:
            tool_name = getattr(tool_message, "name", None)
            tool_result = getattr(tool_message, "content", None)

            if tool_name:
              label = TOOL_LABELS.get(tool_name, f"🔌 {tool_name}")
              status.write(f"✅ **{label} completed**")

              if tool_result:
                with st.expander(f"📦 {label} result"):
                  st.write(tool_result)

          status.write("🔄 **Sending tool result back to LLM...**")

        continue

      # =================== LLM TOKEN STREAM ===================
      message_chunk, metadata = event
      if not isinstance(message_chunk, AIMessageChunk):
        continue

      text = _extract_text(message_chunk.content)
      if text:
        yield text

  # 3. Display streaming response
  with st.chat_message("assistant"):
    status = st.status("🚀 Agent is processing...", expanded=True)
    st.write_stream(_ai_token_stream(status))
    status.update(label="✅ Response complete", state="complete", expanded=False)

  # 4. Save final AI response from LangGraph state
  state = run_async(chatbot.aget_state(CONFIG))
  messages = state.values.get("messages", []) if state and state.values else []

  final_message = ""
  for message in reversed(messages):
    if isinstance(message, AIMessage) and message.content:
      final_message = _extract_text(message.content)
      break

  st.session_state["message_history"].append(
    {"role": "assistant", "content": final_message}
  )

  doc_meta = thread_document_metadata(thread_key)
  if doc_meta:
    doc_list = ", ".join(
      f"{meta.get('filename', fname)} ({meta.get('chunks')} chunks, {meta.get('documents')} pages)"
      for fname, meta in doc_meta.items()
    )
    st.caption(f"Documents indexed: {doc_list}")

st.divider()

# if selected_thread:
#     st.session_state["thread_id"] = selected_thread
#     messages = load_conversation(selected_thread)

#     temp_messages = []
#     for msg in messages:
#         role = "user" if isinstance(msg, HumanMessage) else "assistant"
#         temp_messages.append({"role": role, "content": msg.content})
#     st.session_state["message_history"] = temp_messages
#     st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
#     st.rerun()