import os
from dotenv import load_dotenv
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from IPython.display import Image, display
from pprint import pprint

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")

#State
class State(TypedDict):
    messages: Annotated[list,add_messages]

#Functions
def chatbot(state: State):
    return {"messages": llm.invoke(state["messages"])}

graph_builder = StateGraph(State)

graph_builder.add_node("llmchatbot", chatbot)

graph_builder.add_edge(START, "llmchatbot")
graph_builder.add_edge("llmchatbot", END)

graph = graph_builder.compile()

# png_data = graph.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")

response = graph.invoke({"messages": "Hi"})

pprint(response["messages"][-1])

