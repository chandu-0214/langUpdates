import os
from dotenv import load_dotenv
from langchain_classic import memory
from langchain_groq import ChatGroq
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from langchain_core.tools import tool
memory_saver = MemorySaver()
load_dotenv()




class State(TypedDict):
    # Represents the state of the chatbot within the conversation graph.
    # Contains information about the current context and any relevant data.
    messages:Annotated[list,add_messages]
    


## define llm
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

## graph builder 
graph_builder = StateGraph(State)

@tool
def human_feedback_tool(query:str) -> str:
    """Tool to get request assistance from a human user."""
    human_response = interrupt({'query': query})
    return human_response['data']

## create tavily serach tool
tavily_tool = TavilySearch(max_results=5)
tools = [tavily_tool, human_feedback_tool]
llm_with_tools = llm.bind_tools(tools)

## Node definition 
def chatbot(state: State):
    # Because we will interrupt the flow for human feedback, we need to handle the response accordingly.
    # we disable the parallel execution of tools to ensure human feedback is properly handled.
    return {"messages": llm_with_tools.invoke(state["messages"])}

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
graph_with_tools = graph_builder.compile(checkpointer=memory_saver)
    
## Display the compiled graph with tools in the terminal
graph_with_tools.get_graph().print_ascii()

user_input = "I need some expert guidance for building the AI agent. Could you request assistance for me?"

config = {"configurable": {"thread_id": "1"}}

# Step 1: Start graph execution
events = graph_with_tools.stream(
    {"messages": [HumanMessage(content=user_input)]},
    config,
    stream_mode="values"
)

# Step 2: Consume the stream until human interrupt
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()
        print("\n")

# Step 3: Provide human feedback
human_response = (
    "Sure, I can help you with that. Please provide more details "
    "about the specific guidance you need for building the AI agent. "
    "We recommend checking the official LangChain and LangGraph documentation."
)

# Step 4: Resume graph execution
human_command = Command(
    resume={"data": human_response}
)

events = graph_with_tools.stream(
    human_command,
    config,
    stream_mode="values"
)

# Step 5: Display final response
for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()
        print("\n")































































