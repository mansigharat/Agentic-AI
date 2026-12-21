
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Api is not found")

model = SentenceTransformer("all-MiniLM-L6-v2")

groqmodel = "openai/gpt-oss-120b"

client = Groq(api_key=my_api_key)

documents = [
    "Employees receive 24 days of paid leave per year.",

    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",

    "Employees receive Rs 3000 per month for gym reimbursement.",

    "Employees can claim Rs 2000 per month for home internet.",

    "Employees have a 90 day notice period."
]

document_embeddings = model.encode(documents)


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0
    return np.dot(a, b) / denominator


def retrieve(qembedding):
    scores = []
    for i in range(len(document_embeddings)):

        score = cosine_similarity(
            qembedding,
            document_embeddings[i]
        )

        scores.append((score, documents[i]))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[0]


def ask_llm(question, context):

    sys_prompt = f"""
    Answer in one line only.
    Answer only based on the following context.
    Do not hallucinate.
    If the answer is not available in the context, say you don't know.

    Context:
    {context}
    """

    system_message = {
        "role": "system",
        "content": sys_prompt
    }

    message = {
        "role": "user",
        "content": question
    }

    messages = [system_message, message]

    response = client.chat.completions.create(
        model=groqmodel,
        messages=messages
    )

    answer = response.choices[0].message.content
    return answer


query = "How much vacation do I get?"
qembedding = model.encode(query)
score, context = retrieve(qembedding)
answer = ask_llm(query, context)

print("\nSimilarity Score:", score)
print("\nRetrieved Context:", context)
print("\nFinal Answer:", answer)


