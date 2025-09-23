from langgraph.graph import StateGraph,START,END
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from  typing import Annotated,TypedDict
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.checkpoint.memory import InMemorySaver 

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation'
)

model = ChatHuggingFace(llm=llm)

class chatbot(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

def chatnode(state: chatbot):

    messages = state["messages"]
    response = model.invoke(messages)
    return {'messages': [response]}


graph = StateGraph(chatbot)
graph.add_node("chatnode",chatnode)

graph.add_edge(START,"chatnode")
graph.add_edge("chatnode",END)

checkpoint = InMemorySaver()

chat_bot = graph.compile(checkpointer=checkpoint)

# CONFIG = {'configurable': {'thread_id':'thread-1'}}


# response = chat_bot.invoke (
#         {'messages':[HumanMessage(content='hlw')]},
#                 config=CONFIG
#             )
# 
# print(chat_bot.get_state(config=CONFIG))
