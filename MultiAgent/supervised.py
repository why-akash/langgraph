import os 
import random
from typing import Annotated, TypedDict, List, Literal, Dict, Any
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END, MessagesState, add_messages
from langgraph.prebuilt import ToolNode, tools_condition, create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from datetime import datetime

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "SupervisedMultiAgent"

llm = ChatGroq(model="llama-3.1-8b-instant")

##State Defination 
class SupervisedState(TypedDict):
    """State for the supervised multi-agent system."""
    messages: Annotated[
        List[BaseMessage],
        add_messages
    ]
    next_agent: str = ""
    research_data: str = ""
    analysis: str = ""
    final_report: str = ""
    task_complete: bool = False
    current_task: str = ""

#Supervisor chain
def create_supervisor_chain():
    """Creates a supervisor chain that oversees the agent"""

    supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are supervisor managing a team of agents:
         1. Researcher - Gather information and data
         2. Analyst - Analyze the gathered data and provide insights
         3. Writer - Creates reports and summarise

         Based on the current state and conversation, decide which agent should work next.
         If the task is complete, respond with 'DONE'

         Current State:
         - Has Research Data: {has_research}
         - Has Analysis: {has_analysis}
         - Has Report: {has_report}

         Respond with ONLY the agent name (researcher, analyst, writer) that should work next or 'DONE' if the task is complete.
         """), 
        ("human", "{task}")
    ])

    return supervisor_prompt | llm

def supervisor_agent(state: SupervisedState):
    """Supervisor decides next agent using LLM"""

    messages = state["messages"]
    task = messages[-1].content if messages else "No task"

    has_research = bool(state.get("research_data", ""))
    has_analysis = bool(state.get("analysis", ""))
    has_report = bool(state.get("final_report", ""))

    chain = create_supervisor_chain()
    decision = chain.invoke({
        "has_research": has_research,
        "has_analysis": has_analysis,
        "has_report": has_report,
        "task": task
    })

    decision_text = decision.content.strip().lower()
    print(decision_text)

    if "done" in decision_text or has_report:
        next_agent = "end"
        supervisor_msg = "Supervisor: Task is complete. Ending workflow."
    elif "researcher" in decision_text:
        next_agent = "researcher"
        supervisor_msg = "Supervisor: Researcher will work next."
    elif "analyst" in decision_text:
        next_agent = "analyst"
        supervisor_msg = "Supervisor: Analyst will work next."
    elif "writer" in decision_text:
        next_agent = "writer"
        supervisor_msg = "Supervisor: Writer will work next."
    else:
        next_agent = "end"
        supervisor_msg = "Supervisor: Task seems complete."
    
    return {
        "messages": [AIMessage(content=supervisor_msg)],
        "next_agent": next_agent,
        "current_task": task
    }

def writer_agent(state: SupervisedState):
    """Writer agent that creates reports"""

    research_data = state.get("research_data", "")
    analysis = state.get("analysis", "")
    task = state.get("current_task", "")

    writing_prompt = f"""As a professional writer , create a executive report based on :
    Task: {task}

    Research Finding : {research_data[:1000]}
    Analysis: {analysis[:1000]}

    Create a well-structured report with : 
    1. Executive Summary
    2. Key Findings
    3. Analysis & Insights
    4. Recommendations
    5. Conclusion
    keep it professional and concise
    """

    report_response = llm.invoke([HumanMessage(content=writing_prompt)])
    report = report_response.content

    final_report = f"""
        Final Report 
        {'='*20}
        Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        Task: {task}
        {'='*20}

        {report}

        {'='*20}
        Report compiled by Supervised Multi-Agent System
        """
    return {
        "messages": [AIMessage(content=final_report)],
        "final_report": final_report,
        "next_agent": "supervisor",
        "task_complete": True
    }

def researcher_agent(state: SupervisedState):
    """Researcher agent that gathers information"""

    task = state.get("current_task", "research topic")

    researcher_prompt = f"""
        As a diligent researcher, provide comprehensive information about: {task}.
        Include key: 
        1. key facts and background
        2. Current trends and developments
        3. Important statistics and data points 
        4. Notable experts and sources in the field
        5. Any relevant case studies or examples

        Be consice but thorough
        """
    
    research_response = llm.invoke([HumanMessage(content=researcher_prompt)])
    research_data = research_response.content

    agent_msg = f"Researcher has completed the research on {task}.\nResearch Data: {research_data[:1000]}"

    return {
        "messages": [AIMessage(content=agent_msg)],
        "research_data": research_data,
        "next_agent": "supervisor"
    }

def analyst_agent(state: SupervisedState):
    """Analyst agent that analyzes research data"""

    research_data = state.get("research_data", "")
    task = state.get("current_task", "analysis topic")

    analyst_prompt = f"""
        As a skilled analyst, review the following research data and provide insights and analysis based on the task: {task}.

        Research Data:
        {research_data}

        Provide:
        1. Key insights and interpretations of the data
        2. Identify any patterns or trends
        3. Highlight any surprising findings
        4. Provide context and implications of the findings

        Be analytical and insightful in your response.
    """

    analysis_response = llm.invoke([HumanMessage(content=analyst_prompt)])
    analysis = analysis_response.content

    agent_msg = f"Analyst has completed the analysis on {task}.\nAnalysis: {analysis[:1000]}"

    return {
        "messages": [AIMessage(content=agent_msg)],
        "analysis": analysis,
        "next_agent": "supervisor"
    }
    
def router(state: SupervisedState) -> Literal["supervisor","researcher", "analyst", "writer", "__end__"]:
    """Routes to the next agent based on supervisor's decision"""

    next_agent = state.get("next_agent", "supervisor")

    if next_agent == "end" or state.get("task_complete", False):
        return END
    elif next_agent in ["supervisor", "researcher", "analyst", "writer"]:
        return next_agent
    
    return "supervisor"

##Create Workflow Graph
workflow = StateGraph(SupervisedState)
workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("writer", writer_agent)

workflow.set_entry_point("supervisor")

for node in ["supervisor", "researcher", "analyst", "writer"]:
    workflow.add_conditional_edges(
        node,
        router,
        {
            "supervisor": "supervisor",
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            END: END
        }
    )

graph = workflow.compile()

response = graph.invoke({"messages": [HumanMessage(content="What is the impact of AI on the job market?")]})

for m in response["messages"]:
    m.pretty_print()
# png_data = graph.get_graph().draw_mermaid_png()

# with open("langgraph.png", "wb") as f:
#     f.write(png_data)

# print("Graph saved as langgraph.png")