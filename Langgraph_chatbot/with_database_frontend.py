import streamlit as st 
from with_database_backend import chatbot,model,retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessageChunk,AIMessage
import uuid


# *************** STEPS TO ADD CONTINUE CHAT FEATURE *************    
#  ADDING THE CONTINUE CHAT FEATURE IN THE STREAMING CHAT 
# 1. ADD sidebar in UI 
# 2. Logic to create continue thread feature and add the thread_id to the session memory
# 3. display all thread_ids below my conversation 


# *********************** UTILITY FXN *************************************************************************************************

def generate_thread_id():
  thread_id=str(uuid.uuid4())
  return thread_id

#==========================================================================================

def new_chat():
  thread_id=generate_thread_id()
  add_thread_to_list(thread_id)
  st.session_state['thread_id']=thread_id
  st.session_state['message_history']=[]

#==========================================================================================

def add_thread_to_list(thread_id):
  if thread_id not in st.session_state['chat_threads']:
    st.session_state['chat_threads'].append(thread_id)

#==========================================================================================

def get_message_history_stored_in_memory(thread_id):
  config = {
      'configurable': {
          'thread_id': thread_id
      }
  }
  state = chatbot.get_state(config)
  return state.values.get('messages', [])

#==========================================================================================
   
def load_to_session_history(thread_id):
  # format data and change sesion storage on changing convo
  #  session ==> new thread_id, new message_history
  
  # 1.load the thread and it messages from langraph state 
  st.session_state['thread_id']=thread_id
  messages=get_message_history_stored_in_memory(thread_id)

  # 2. add this in message_history, by formating it into the {role , content} format
  temp_messages=[]
  for message in messages:
    if isinstance(message,HumanMessage):
      role='user'
    if isinstance(message,AIMessage):
      role='assistant'
    temp_messages.append({'role':role, 'content':message.content})

  st.session_state['message_history']=temp_messages

#==========================================================================================


# *********************** SESSION SETUP (PERSISTENCE) ****************************************************************************
# message history ==> session, not dictionary 
# session ==> session memory = do not vanished on enter 
# dict ==> runtime memory = vanished on the enter 

if 'message_history'  not in st.session_state:  
  st.session_state['message_history']=[]
  # [{'role':,'content':}]

if 'thread_id' not in st.session_state:
  st.session_state['thread_id']=generate_thread_id()
    
if 'chat_threads' not in st.session_state:
  st.session_state['chat_threads']= retrieve_all_threads()

if 'convo_names' not in st.session_state:
  st.session_state['convo_names']={}
  # {'thread_id':'thread name wrt first human message'}

# 
add_thread_to_list(st.session_state['thread_id'])


# ****************************** Adding name of convo to the current convo ********************************************

thread_id = st.session_state["thread_id"]
convo_names = st.session_state['convo_names']
messages = st.session_state['message_history']

# 1. Initialize default name if thread isn't tracked yet
if thread_id not in convo_names:
    convo_names[thread_id] = "Empty Conversation" if len(messages) == 0 else ""

# 2. Generate a title once the first message arrives

# if (convo_names[thread_id] in ("Empty Conversation", "")) and len(messages) > 0:
    
#     first_msg = messages[0]['content']
#     response = model.invoke(
#         f"Give me a short conversation title (3-5 words, no quotes) for this starting message: {first_msg}"
#     )
#     convo_names[thread_id] = response.content.strip()


for thread_id in st.session_state['chat_threads']:
  if (not convo_names.get(thread_id)) or (convo_names[thread_id] in ("Empty Conversation", "")) and len(get_message_history_stored_in_memory(thread_id)) > 0:
      
      first_msg = get_message_history_stored_in_memory(thread_id)[0].content
      response = model.invoke(
          f"Give me a short conversation title (3-5 words, no quotes) for this starting message: {first_msg}"
      )
      convo_names[thread_id] = response.content.strip()


# *********************** SIDE BAR UI  ****************************************************************************
st.sidebar.title('ChatBot \n -by Mukul')

if st.sidebar.button('New chat'):
  new_chat()

st.sidebar.header('My Conversations')

# print chat with names 
for thread_id in st.session_state['chat_threads'][::-1]:
  name=st.session_state['convo_names'].get(thread_id)
  if not name :
    name="Empty Conversation"
    st.session_state['convo_names'][thread_id]=name
    
  if st.sidebar.button(name, key=f"thread-{thread_id}", use_container_width=True):
    load_to_session_history(thread_id)
    st.rerun()


# ******************** print all the prev messages from the history *******************************

for message in st.session_state['message_history']:
  with st.chat_message(message['role']):
    st.text(message['content'])

# ************************** create config  *********************************************************

CONFIG={'configurable':{'thread_id':st.session_state['thread_id']}}

# ************************ TAKE INPUT AND SHOW RESPONSE WITH STREAMING ***************************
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

    # ========================================================
    # Extract TEXT from given CONTENT 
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

    
    # ========================================================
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

    # ========================================================
    # 3. show extracted message as stream of tokens and store complete respnse in history
    with st.chat_message("assistant"):
        ai_message = st.write_stream(_ai_token_stream())

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
