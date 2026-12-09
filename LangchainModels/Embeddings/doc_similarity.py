from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()


embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',model_kwargs={
    'truncate_dim':2     #truncate dim specifies the vector size of the embedding for each sentence.
})
  

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

# vector = embedding.embed_documents(documents)

query='tell me about Rohit'

doc_embeddings=embedding.embed_documents(documents)     #embed documents method expects a list.
query_embeddings=embedding.embed_query(query)

scores=cosine_similarity([query_embeddings],doc_embeddings)[0]
print(scores)
print("Similarity score is :",scores)

index,score=    sorted(list(enumerate(scores)),key=lambda x :x[1])[-1]      #we can also use index=argmax(scores) and then score =scores[index]
                                                                            #argmax returns the index of the highest value.It is a numpy function.
print(documents[index])


# print(str(vector))