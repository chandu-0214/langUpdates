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

## Node definition 
def chatbot(state: State):
    # Process the current state and generate a response using the LLM.
    # Append the response to the state's messages.
    
    return {"messages": llm.invoke(state["messages"])}

## graph builder 
graph_builder = StateGraph(State)
## Adding Nodes and Edges to the graph
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

## Compile the graph
graph = graph_builder.compile()

# ## Display the compiled graph in the terminal
# graph.get_graph().print_ascii()

# # Generate Mermaid diagram
# mermaid_code = graph.get_graph().draw_mermaid()
# print(mermaid_code)


## Run the Graph
# response = graph.invoke({"messages": "Hi"})
# print(response["messages"][-1].content)


## Stream responses from the graph
# for event in graph.stream({"messages": "what is the present weather in bangalore"}):
#     for value in event.values():
#         print(value['messages'].content)


## create tavily serach tool
tavily_tool = TavilySearch(max_results=5)
# print(tavily_tool.invoke("Provide me the Today AI news"))


## Basic custom function tool

def multiply(a: int, b: int) -> int:
    """
    Multiply two integers and return the result.
    Args:
        a (int): The first integer.
        b (int): The second integer.

    Returns:
        int: The product of the two integers.
    """
    return a * b


## Bind all tools to llm

total_tools = [tavily_tool, multiply]
llm_with_tools = llm.bind_tools(total_tools)

## create graph with tools

def chatbot_tool(state: State):
    return {"messages": llm_with_tools.invoke(state["messages"])}

tool_node = ToolNode(total_tools)
graph_tool_builder = StateGraph(State)
graph_tool_builder.add_node("chatbot_tool", chatbot_tool)
graph_tool_builder.add_node("tools", tool_node)

graph_tool_builder.add_edge(START, "chatbot_tool")
graph_tool_builder.add_conditional_edges(
    "chatbot_tool",
    # If the condition for using tools is met, transition to the "tools" node.
    # Otherwise, continue with the normal chatbot flow.
    tools_condition,
)
# graph_tool_builder.add_edge("tools", END)

graph_tool_builder.add_edge("tools", "chatbot_tool") ## to make ReACT Agent

## Compile the graph with tools
# graph_with_tools = graph_tool_builder.compile() ## without memory

graph_with_tools = graph_tool_builder.compile(checkpointer=memory_saver)

## Display the compiled graph with tools in the terminal
graph_with_tools.get_graph().print_ascii()

## Generate Mermaid diagram for the graph with tools
mermaid_code_tools = graph_with_tools.get_graph().draw_mermaid()
# print(mermaid_code_tools)


# response = graph_with_tools.invoke({"messages": "what is my name"})
# # print(response)
# # print(response["messages"][-1].content)


# for m in response["messages"]:
#     m.pretty_print()

## we need to create a thread id
config = {"configurable": {"thread_id": "1"}}

## Example of invoking the graph with the thread id
response = graph_with_tools.invoke({"messages": "My name is Chandu"}, config=config)
response = graph_with_tools.invoke({"messages": "what is my name"}, config=config)
for m in response["messages"]:
    m.pretty_print()









