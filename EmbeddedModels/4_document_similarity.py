from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = ["virat  kohli is an Indian cricketer and former captain of the Indian national team. He is widely regarded as one of the greatest batsmen in the history of cricket.",
             "Ms dhoni is a former Indian cricketer and captain of the Indian national team. He is widely regarded as one of the greatest wicket-keeper batsmen in the history of cricket.",
               "Sachin Tendulkar is a former Indian cricketer and captain of the Indian national team. He is widely regarded as one of the greatest batsmen in the history of cricket.",
            "Rohit Sharma is an Indian cricketer and the current player of the Indian national team. He is widely regarded as one of the greatest opening batsmen in the history of cricket."
            "jasprit bumrah is an Indian cricketer and the current player of the Indian national team. He is widely regarded as one of the greatest fast bowlers in the history of cricket.",]

query = "tell me about virat kohli."


doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)


scores = cosine_similarity([query_embedding], doc_embeddings)

index, score = sorted(list(enumerate(scores[0])), key=lambda x:x[1], reverse=True)[0]

print(query)
print(documents[index])
print(f"Similarity score is: {score}")