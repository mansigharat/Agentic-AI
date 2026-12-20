import os
from pathlib import Path
from dotenv import load_dotenv
from groq  import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(a, b):
    return np.dot(a,b) / (
        np.linalg.norm(a)*np.linalg.norm(b)
    )


model = SentenceTransformer("all-MiniLM-L6-v2")
text="Machine learning is fun"
embedding=model.encode(text)
print(embedding[:10])

t1="There are 24 paid leaves"
t1="There are 24 vacation days"
