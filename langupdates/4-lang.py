import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.messages import AIMessage, HumanMessage, SystemMessage
load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b"
)
## Messages in the conversation
messages = [
    SystemMessage(content="You are a Poetry Expert and in simple English. Make sure the the length of the poem is below 100 words."),
    HumanMessage(content="Write the poem about nature."),
    AIMessage(content="Here is a poem about nature. Use the beauty od Sahyadri mountains. write in a lyrical style. Use the Rhyming scheme.")
]
# response = model.invoke(messages)
# print(response.content)


## StructuredOutput the response with pydantic model

from pydantic import BaseModel, Field

class Movie(BaseModel):
    title: str = Field(..., description="Title of the movie")
    director: str = Field(..., description="Director of the movie")
    year: int = Field(..., description="Release year of the movie")
    genre: str = Field(..., description="Genre of the movie")
    rating: float = Field(..., description="Rating of the movie out of 10")
    description: str = Field(..., description="Short description of the movie in 50 words")
    duration: int = Field(..., description="Duration of the movie in minutes")
    language: str = Field(..., description="Language of the movie")
    cast: list[str] = Field(..., description="List of main cast members of the movie. length should be below 10")

movie_message = [
    SystemMessage(content="You are a Movie Expert"),
    HumanMessage(content="Suggest a Romantic movie in Telugu."),
]
model_with_structured_output = model.with_structured_output(Movie)

response = model_with_structured_output.invoke(movie_message)
print(response)



