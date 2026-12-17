from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

model = ChatOpenAI(model="gpt-5.4", temperature=0)
result = model.invoke("What is the capital of India?")
print(result)

# reusult will not be only in plain text, it will be in a structured format, typically as a dictionary or an object that contains additional metadata along with the response. You may need to access the specific field that contains the text response. For example, if the result is a dictionary, you might access it like this:
print(result.content)
# to see only content 