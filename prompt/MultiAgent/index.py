import os 
from typing import Annotated, TypedDict, List, Literal
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END, MessagesState, add_messages
from langgraph.prebuilt import ToolNode, tools_condition, create_react_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class AgentState(MessagesState):
    messages: Annotated[
        List[BaseMessage],
        add_messages
    ]
    next_agent: str  #which agent should go next

@tool
def search_web(query: str) -> str:
    """Searches the web for the given query and returns a summary of the results."""
    search = TavilySearch(max_results=2)
    results = search.invoke(query)
    return str(results)

@tool
def write_summary(content: str) -> str:
    """Writes a summary of the given content."""
    summary = f"Summary of the content:\n\n{content[:500]}..."  # Placeholder summary logic
    return summary

llm = ChatGroq(model="llama-3.1-8b-instant")

#define agent
def rearcher_agent(state: AgentState):
    """Agent that searches the web for information"""
    messages  = state["messages"]
    
    #add system prompt to guide the agent's behavior
    system_msg = SystemMessage(content="You are a research assistant, Use the search_web tool to find information ")

    #Call llm with tools 
    researcher_llm = llm.bind_tools([search_web])
    response = researcher_llm.invoke([system_msg] + messages)
    return {
        "messages": [response],
        "next_agent": "writer"
    }

def writer_agent(state: AgentState):
    """Writer agent that creates summaries"""

    messages = state["messages"]

    system_msg = SystemMessage(content="You are a technical writer, Review the conversation and create a clear concise summary of the findings")

    response = llm.invoke([system_msg] + messages)

    return {
        "messages": [response],
        "next_agent": "end"
    }

#Build the graph
workflow = StateGraph(AgentState)

#Add nodes
workflow.add_node("researcher", rearcher_agent)
workflow.add_node("writer", writer_agent)

#Add edges
workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", END)

final_workflow = workflow.compile()

response = final_workflow.invoke({"messages": "What is the latest news on AI?"})


response.pretty_print()

# png_data = final_workflow.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")