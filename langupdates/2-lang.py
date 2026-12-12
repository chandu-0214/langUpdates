import os
from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model

chat_model = init_chat_model(
    model="gpt-4o"
)
# response = chat_model.invoke("what is the langchain")

## we can use Groq also
from langchain_groq import ChatGroq

chat_groq = ChatGroq(
    model="qwen/qwen3.8-27b"
)
# response_groq = chat_groq.invoke("How is the weather in Bangalore")
# print(response_groq.content)
## We can use ChatOpenAI
from langchain_openai import ChatOpenAI

chat_openai = ChatOpenAI(
    model="gpt-4o"
)
# response_openai = chat_openai.invoke("what is the langchain")
# print(response_openai.content)
 ## we can use stream the responses
stream_response = chat_openai.stream("what is the langchain")
print("Stream successful")
for chunk in stream_response:
    print(chunk.text, end="", flush=True)