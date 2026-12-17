from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

llm = OpenAI(model='gpt-5.4', temperature=0)

result = llm.invoke("What is the capital of India?")

print(result)
