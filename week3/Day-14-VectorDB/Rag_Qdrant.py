import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


load_dotenv()

QDRANT_URL=os.getenv("QDRANT_URL")
QDRANT_API_KEY=os.getenv("QDRANT_API_KEY")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")


#part2 connect to QDRANT

client= QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("connected to Qdrant Cloud")

# part3 create QDRANT COLLECTION

COLLECTION_NAME="knowledge"
EMBEDDING_SIZE =384

# delete collection if already existed

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existed collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)


# create collection

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,  #384
        distance=Distance.COSINE,  # cosine -algorithm
    ),
)
print(f"Created collection:{COLLECTION_NAME}")
print(f"vector size:{EMBEDDING_SIZE}")
print("Distance:COSINE")

# part 4- LOAD OUR KNOWLEDGE

with open("knowledge.txt","r",encoding="utf-8") as f:
    documents=[
        line.strip()
        for line in f
        if line.strip()

    ]  # make document array- ["line1","line2","line3",...]

print(f"Loaded {len(documents)} documents")


# part 5- create embedding

print("Loading embedding model...")

model=SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model ready")

embeddings= model.encode(documents) # encoding done of documents lines

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")


#part 6 - create qdrant points

points=[]

for i, embedding in enumerate(embeddings):
    point=PointStruct(
        id=i+1, # id =1
        vector=embedding.tolist(),
        payload={
            "text":documents[i]
        }
    )

    points.append(point)

# part 7 upload to qdrant 

client.upsert( # upload +insert
    collection_name=COLLECTION_NAME,
    points=points
 )

print(f"Uploaded {len(points)} document to qdrant")


# part 8-search QDRANT

def search(query, top_k=3):  # top 3 result retrieve
    # convert the que into embedding
    query_vector=model.encode(query).tolist()

    # search Qdrant for similar vectors
    results=client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results

# part 9 Test Search

query="How many vacation days do i get?"

results=search(query,top_k=3)

print("\n Search results:")

for result in results:
     print(f"Scores: {result.score:.3f}")
     print(result.payload["text"])
     print()


#  part 10: connect to GROQ

groq_client=Groq(
    api_key=GROQ_API_KEY
)

# part 11: ask llm

def ask_llm(question,context):
   prompt=f"""Answer the question using only the information provided below.

     Context:{context}

     Question:{question}
     If the answer not present in context, say:
     "I don't know based on the provided information."
"""

   response=groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{
             "role":"user",
              "content":prompt
        }
        ]
    )
   
   return response.choices[0].message.content


# part 12: complete RAG PIPELINE

question="How many vacations days do i get"

results=search(question,top_k=3)

   # extract text from the search results

context="\n".join(
       result.payload["text"]
       for result in results
)

answer= ask_llm(question, context)

print("\n Final Answer")
print(answer)