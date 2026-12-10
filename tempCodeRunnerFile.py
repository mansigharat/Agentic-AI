import os
from pathlib import path
from dotenv import load_dotenv
from groq  import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Api is not found")

client = Groq(api_key=my_api_key)
model="GPT-OSS 120B"
role="user"
prompt="Who prime minister of India?"
message={
    "role":role,
    "prompt":prompt
}

messages=[message]

response= client.chat.completion.create(model=model, messsages=messages)
print(response)