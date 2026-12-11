import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="google/gemma-4-26B-A4B-it:deepinfra",
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
    temperature=0.7,
    max_tokens=150
)

response = llm.invoke("Explain machine learning in simple words.")

print(response.content)