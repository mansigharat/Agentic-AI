import os
from pathlib import Path
from dotenv import load_dotenv
from groq  import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Api is not found")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"

knowledge_base={
    'age': "the age of Manasi Gharat is 20 years",
    "net worth":"the net worth of manasi is €1000K"
}

def retrieve_info(question):
    question=question.lower()
    if "age" in question:
        return knowledge_base["age"]
    elif "net worth" in question:
        return knowledge_base["net worth"]
    else:
        return None

def ask_llm(question):

    context = retrieve_info(question)
    
    sys_prompt= f"answer in oen line only. Answer only based on {context} don't hallucinate"

    system_message={
        "role":"system",
        "content":sys_prompt
    }

    message={
        "role":"user",
        "content":question
    }

    messages=[message,system_message]

    response=client.chat.completions.create(
        model=model,
        messages=messages
    )

    answer=response.choices[0].message.content
    return answer

question="what is Manasi's net worth?"

print(ask_llm(question))
