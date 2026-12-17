import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MY_API_KEY = os.getenv("GROQ_API_KEY")

if not MY_API_KEY:
    raise ValueError("API not found")

client = Groq(api_key=MY_API_KEY)
model = "openai/gpt-oss-120b"
role="user"
prompt="Who is the prime minister of India?"
message={
    "role": role,
    "content": prompt
}

messages=[message]

response= client.chat.completions.create(model=model, messages=messages)
print(response.choices[0].message.content)
