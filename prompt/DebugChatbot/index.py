import os
from dotenv import load_dotenv
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import BaseMessage, add_messages
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from IPython.display import Image, display
from pprint import pprint
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "DebugChatbot"

llm = ChatGroq(model="llama-3.1-8b-instant")

#Tools
@tool
def multiply(a: float, b: float):
    """Multiplies a anad b
    args: 
        a (float): The first number
        b (float): The second number
    returns:
        float: The product of a and b
    """
    return a * b

tavily = TavilySearch(max_results=1)

tools = [multiply, tavily]
tool_node = ToolNode(tools)

llm_with_tools = llm.bind_tools(tools)

#State Graph
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

#Node Functions Definations
def tool_calling_llm(state: State):
    return {"messages": llm_with_tools.invoke(state["messages"])}

#graph building
builder = StateGraph(State)

#node
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", tool_node)

#edges
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm", tools_condition)
builder.add_edge("tools", "tool_calling_llm")

graph = builder.compile()

response = graph.invoke({"messages": "give me the recent POKEMON NEWS and then multiply 5 and 6"})


for m in response["messages"]:
    m.pretty_print()

# png_data = graph.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")