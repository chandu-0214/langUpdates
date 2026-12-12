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
from langsmith import traceable

memory_saver = MemorySaver()
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "my-tracing-project"

## define llm
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

## state Graph with tool calls

@tool
def add(a: int, b: int) -> int:
    """Add two integers a and b and return the result."""
    return f'result of two given numbers is {a} + {b} = {a + b}'

tools = [add]
tool_mode = ToolNode(tools)
class State(TypedDict):
    messages: Annotated[list, add_messages]

llm_with_tools = llm.bind_tools(tools)


def call_llm_with_tools(state: State) -> State:
    """Call the LLM with tools and return the response."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


## Graph compile

builder = StateGraph(State)
builder.add_node("llm_with_tools", call_llm_with_tools)
builder.add_node("tools", tool_mode)
builder.add_conditional_edges("llm_with_tools", 
            # If the LLM response includes tool calls, route to the tool node
            tools_condition )
builder.add_edge(START, "llm_with_tools")
builder.add_edge("tools", END)
graph = builder.compile()

graph.get_graph().print_ascii()

response = graph.invoke({"messages": [HumanMessage(content="what is AI")]})
for m in response["messages"]:
    m.pretty_print()





