import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b"
)

@tool
def get_weather(location: str) -> str:
    """Get the weather for a given location."""
    return f"The weather in {location} is sunny."

model_tools = [get_weather]
model_with_tools = model.bind_tools(model_tools)

# Example usage
response = model_with_tools.invoke("Get the weather for Bangalore")
print(response.tool_calls)
