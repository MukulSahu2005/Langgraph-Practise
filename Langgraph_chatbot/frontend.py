import streamlit as st 
from backend import chatbot
from langchain_core.messages import HumanMessage
# message history == session not dictionary 
#  sesssion == session memory = do not vanished on enter 

# dict == runtime memory = vanished on the enter 
#  created list of dictionary in start 

if 'message_history'  not in st.session_state:
  st.session_state['message_history']=[]


# print all the prev messages from the history 
for message in st.session_state['message_history']:
  with st.chat_message(message['role']):
    st.text(message['content'])


user_input= st.chat_input("Type Here ..")


#  create config 
CONFIG={'configurable':{'thread_id':'thread-1'}}

if(user_input):

  # added in history + show 
  st.session_state['message_history'].append({'role':'user', 'content':user_input})
  with st.chat_message('user'):
    st.text(user_input)


  #  generate ai_response 
  response=chatbot.invoke({'messages':[HumanMessage(content=user_input)]}, config=CONFIG)
  ai_message=response['messages'][-1].content
  # added in history + show 
  st.session_state['message_history'].append({'role':'assistant', 'content':ai_message})
  with st.chat_message('assistant'):
    st.text(ai_message)



    