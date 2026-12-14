from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph,START,END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict,Literal,Annotated
import operator
from pydantic import BaseModel,Field
from langchain_core.messages import BaseMessage
from langchain_core.messages import HumanMessage

# APPLY PERSISTANCE USING MEMORY 
from langgraph.checkpoint.memory import InMemorySaver ,MemorySaver
# SQLite database 
from langgraph.checkpoint.sqlite import SqliteSaver

# ***************************************************
model=ChatGroq(model='openai/gpt-oss-20b')

# ***************************************************
# state 
from langgraph.graph.message import add_messages
class ChatState(TypedDict):
  messages:Annotated[list[BaseMessage], add_messages]

# ***************************************************
# node fxn = CHAT NODE 
# 1. get msg 
# 2. ask llm 
# 3. give response

def chat_node(state:ChatState): 
  message=state['messages']  
  response=model.invoke(message)
  return {
    'messages':[response]
  }

# ***************************************************
# workflow 
graph=StateGraph(ChatState)
graph.add_node('chat_node',chat_node)
graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

## ***************************************************
# ADDS MEMORY  AND COMPLE
# memory = MemorySaver()

# NEED TO CONNECT TO THE SQL DB BEFORE USING IT AS DB 
import sqlite3
conn=sqlite3.connect(database='chatbot.db', check_same_thread=False)
checkpointer=SqliteSaver(conn=conn)

chatbot = graph.compile(checkpointer=checkpointer)

# print(checkpoint for checkpoint in checkpointer.list(None):)

def retrieve_all_threads():
  all_therads=set()
  for checkpoint in checkpointer.list(None):
      all_therads.add(checkpoint.config['configurable']['thread_id'])
  return list(all_therads)
  
## ***************************************************



#  PRACTISE == dont read
# # GENERATOR 
# stream=chatbot.stream(
#   {'messages':[HumanMessage(content='what is receipe to make pizza')]},
#   config={'configurable':{'thread_id':'thread-1'}} ,
#   stream_mode='messages'
# )

# # print(type(stream)) = created the generater = which returns object and use that object/token one by one and print them 

# # Print the data 
# for message_chunk, metadata in stream:
#   if(message_chunk.content):
#     print(message_chunk.content, end=' ', flush=True)



# test 
# CONFIG={'configurable':{'thread_id':'thread-4'}}
# response= chatbot.invoke(
#                           {'messages':[HumanMessage(content='i m good wbu')]}, 
#                           config=CONFIG,
#                         )

# print(response)
