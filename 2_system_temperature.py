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
role="user"
prompt="Suggest name for food company. only suggest only one name"

system_message={
    "role":"system",
    "content": "You are a Product Manager. Suggest me name for my food brand",
  
}

message={
    "role":role,
    "content":prompt
}

messages=[system_message,message]

response= client.chat.completions.create(model=model, messages=messages,temperature=2)
print(response.choices[0].message.content)