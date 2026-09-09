import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())

from langchain_groq import ChatGroq

OpenAIGroqChatModel = ChatGroq(
    model="openai/gpt-oss-20b" , max_tokens = 4096
)

qwenChatModel = ChatGroq(
    model="qwen/qwen3.8-27b"
)

messages = [
    ("system", "You are an historian expert in the Kennedy family."),
    ("human", "How many members of the family died tragically?"),
]

print("\n----------\n")

print("How many members of the family died tragically? - OpenAIGroq Response:")

print("\n----------\n")

OpenAIGroqResponse = OpenAIGroqChatModel.invoke(messages)

print(OpenAIGroqResponse.content)

print("\n----------\n")

print("How many members of the family died tragically? - Qwen Response:")

print("\n----------\n")

qwenResponse = qwenChatModel.invoke(messages)

print(qwenResponse.content)