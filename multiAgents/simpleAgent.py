import os
from dotenv import load_dotenv
from langchain_classic import memory
from langchain_groq import ChatGroq
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from langchain_core.tools import tool
from langsmith import traceable

memory_saver = MemorySaver()
load_dotenv()


## define llm
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)


class AgentState(MessagesState):
    next_agent: str # The next agent to handle the conversation

@tool
def web_search(query: str) -> str:
    """Perform a web search for the given query."""
    """use the TavilySearch tool to perform the web search."""
    search_tool = TavilySearch(max_results=3)
    results = search_tool.invoke({"query": query})
    return str(results)

@tool
def write_summary(text: str) -> str:
    """Write a summary of the given text."""
    return f"Summary: {text[:500]}"


# Define the researcher agent
def researcher_agent(state: AgentState) -> AgentState:
    """The researcher agent that performs web searches and writes summaries."""
    messages = state["messages"]
    system_msg = SystemMessage(content="You are a researcher assistant. Your role is to perform web searches using the web_search tool to find the information requested by the user.")
    researcher_llm = llm.bind_tools([web_search])
    response = researcher_llm.invoke([system_msg] + messages)
    return  {
        "messages": [response],
        "next_agent": "writer"
    }


def writer_agent(state: AgentState) -> AgentState:
    """The writer agent that writes summaries based on the researcher's findings."""
    messages = state["messages"]
    system_msg = SystemMessage(content="You are a writer assistant. Your role is to write summaries based on the information provided by the researcher.")
    user_messages = [message for message in messages if isinstance(message, HumanMessage)]
    response = llm.invoke([system_msg] + user_messages + [messages[-1]])
    return {
        "messages": [response],
        "next_agent": "end"
    }



## Tool execution node
def execute_tool(state: AgentState) -> AgentState:
    """Execute any pending tool calls."""
    messages = state["messages"]
    last_message = messages[-1]
    # check if there are tools call to execute
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_node = ToolNode([web_search, write_summary])
        response = tool_node.invoke(state)
        return response
    return state

# create a multi agent graph workflow

workflow = StateGraph(AgentState)

# Add nodes to the workflow
workflow.add_node("researcher", researcher_agent)
workflow.add_node("tools", ToolNode([web_search]))
workflow.add_node("writer", writer_agent)

# define flow between agents
workflow.set_entry_point("researcher")
workflow.add_conditional_edges("researcher", tools_condition, {"tools": "tools", END: "writer"})
workflow.add_edge("tools", "researcher")
workflow.add_edge("writer", END)

final_workflow = workflow.compile()

# invoke the final workflow 


final_state = final_workflow.invoke({"messages": [HumanMessage(content="Please research and summarize the latest advancements in AI.")]})
for m in final_state["messages"]:
    m.pretty_print()

































