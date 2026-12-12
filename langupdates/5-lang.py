import os
from dotenv import load_dotenv
from langchain_classic import memory
from langchain_groq import ChatGroq
from langchain.messages import AIMessage, HumanMessage, SystemMessage
load_dotenv()
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


## Functions tools for send email and receive mail
def read_email_tool(email_id: str) -> str:
    """Mock function to read an email by its ID"""
    return f"Email content for ID: {email_id}"

def send_email_tool(to: str, subject: str, body: str) -> str:
    """Mock function to send an email"""
    return f"Email sent to {to} with subject '{subject}' and body '{body}'"


## create agent

agent = create_agent(
    model="gpt-4o",
    tools=[read_email_tool, send_email_tool],
    checkpointer=InMemorySaver(),
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={
            "send_email_tool": {
                "allowed_decisions": ["approve", "reject",'edit']
            },
            "read_email_tool": False
        }
    )]
)

config = {"configurable":{
    "thread_id":"test-approve"
}}

## step-1 request
result = agent.invoke(
    config=config,
    input={"messages": [HumanMessage(content="Send this John@test.com with subject 'Hello' and body 'How are you?'")]}
)

print(result)
if "__interrupt__" in result:
    print("Interrupt detected:")
    result = agent.invoke(
        Command(
            resume={
                "decisions": [
                    {"type": "approve"}
                ]
            }
        ),
        config=config
    )



print(result)
















