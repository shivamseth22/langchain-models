from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv  

load_dotenv()  # Load environment variables from .env file

model = ChatAnthropic(model="claude-3", temperature=0)
result = model.invoke("What is the capital of India?")
print(result)       