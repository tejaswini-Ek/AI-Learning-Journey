from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

print("Script started...")
def cosine_similarity(a,b):
   return np.dot(a,b)/(np.linalg.norm(a)* np.linalg.norm(b))

t1="There are 24 paid leaves"
t2="there are 24 vacation days"


model=SentenceTransformer("all-MiniLM-L6-v2")
text="Machine Learning is fun"

# embedding=model.encode(text)
# print(embedding.shape)
# print(embedding[:10])

e1=model.encode(t1)
e2=model.encode(t2)
print(cosine_similarity(e1,e2))
print("Script ended...")