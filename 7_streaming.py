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

prompt="Explain How internet works?"

message={
    "role":role,
    "content":prompt
}

messages=[message]

# response= client.chat.completions.create(model=model, messages=messages)
# print(response.choices[0].message.content)

stream = client.chat.completions.create(model=model, messages=messages, stream=True)

for chunk in stream:
    content = chunk.choices[0].delta.content
    if content:
        print(content,end="", flush=True)
