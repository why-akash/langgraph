import os
from dotenv import load_dotenv
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from IPython.display import Image, display
from pprint import pprint
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"

llm = ChatGroq(model="llama-3.3-70b-versatile")

#Tools
tavily = TavilySearch(max_results=1)

#Custom Functions
def multiply(a: int, b: int):
    """Multiplies a and b
    Args: 
        a (int): The first number
        b (int): The second number

    Returns:
        int: The product of a and b
    """
    return a * b

tools = [tavily, multiply]

llm_with_tools = llm.bind_tools(tools)

#State
class State(TypedDict):
    messages: Annotated[list,add_messages]

#Node Functions Definations
def tool_calling_llm(state: State):
    return {"messages": llm_with_tools.invoke(state["messages"])}

#nodes
builder = StateGraph(State)

builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode(tools))

#edges
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm",tools_condition)
builder.add_edge("tools", "tool_calling_llm")

graph = builder.compile()

response = graph.invoke({"messages": "give me the recent ai news and then multiply 5 and 6"})


for m in response["messages"]:
    m.pretty_print()



#Functions
# def chatbot(state: State):
#     return {"messages": llm.invoke(state["messages"])}

# graph_builder = StateGraph(State)

# graph_builder.add_node("llmchatbot", chatbot)

# graph_builder.add_edge(START, "llmchatbot")
# graph_builder.add_edge("llmchatbot", END)

# graph = graph_builder.compile()

# png_data = graph.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")

# response = graph.invoke({"messages": "Hi"})

# pprint(response["messages"][-1])

