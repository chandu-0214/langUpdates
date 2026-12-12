import os
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent

def get_weather(location: str) -> str:
    """Fetches the weather for a given location.

    Args:
        location (str): The location to fetch the weather for.

    Returns:
        str: A message indicating the weather fetch for the location.
    """
    return f"Fetching weather for {location}"
agent = create_agent(
    model="gpt-4o",
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)
## run the agent
response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What's the weather like in New York?"
        }
    ]
})
print(response["messages"][-1].content)