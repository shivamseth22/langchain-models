from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

embeddings = OpenAIEmbeddings(model="text-embedding-3-large" , dimensions=32)

documents = [
    "The capital of India is New Delhi.",
    "The capital of West Bengal is Kolkata.",
    "The capital of France is Paris."
]

# jitna dimenssion utna context 

result = embeddings.embed_documents(documents)

print(str(result))
