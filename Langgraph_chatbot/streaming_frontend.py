import streamlit as st 
from backend import chatbot
from langchain_core.messages import HumanMessage, AIMessageChunk


# *********************** PERSISTENCE ****************************
# message history ==> session, not dictionary 
# session ==> session memory = do not vanished on enter 
# dict ==> runtime memory = vanished on the enter 

if 'message_history'  not in st.session_state:
  st.session_state['message_history']=[]


# ************************* SHOW PAST MESSAGES **************************
# print all the prev messages from the history 
for message in st.session_state['message_history']:
  with st.chat_message(message['role']):
    st.text(message['content'])

# ***************************************************
#  create config 
CONFIG={'configurable':{'thread_id':'thread-1'}}

# ***************************************************
user_input= st.chat_input("Type Here ..")


# AFTER GETTING INPUT:
# 1. add input to history & show in conversation 
# 2. give it to AI to get response/stream => generator fxn => stream 
# 3. extract the text in the stream one by one 
# 4. show the extracted text using the st.stream 
# 5. add ai_response in history and show convo

if(user_input): 
    # 1. add and show user_message 
    st.session_state['message_history'].append({'role':'user', 'content':user_input})
    with st.chat_message('user'):
        st.text(user_input)


    # Extract TEXT from CONTENT 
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

    # Extract message one by one from LLM 
    def _ai_token_stream():
        for message_chunk, metadata in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode="messages",
        ):
            # Skip tool outputs and non-AI chunks
            if not isinstance(message_chunk, AIMessageChunk):
                continue

            # Optional: skip streaming tokens from specific subgraphs or internal nodes
            # if metadata.get("langgraph_node") == "internal_node":
            #     continue
            
            # Extract Data from message chunk from generator 
            text = _extract_text(message_chunk.content)
            if text:
                yield text


    # 3. show extracted ,essage as stream of tokens and store complete respnse in history
    with st.chat_message("assistant"):
        ai_message = st.write_stream(_ai_token_stream())

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})

# ***************************************************
