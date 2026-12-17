from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline


print("1. Starting model loading...")

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(max_new_tokens=50, temperature=0.5)
)

print("2. Model loaded successfully!")

model = ChatHuggingFace(llm=llm)

print("3. Starting inference...")

result = model.invoke("What is the capital of India?")

print("4. Response received!")
print(result.content)