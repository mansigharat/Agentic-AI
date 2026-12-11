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

prompt1="Hi"
prompt2="define time travel"
prompt3="write 100 words about Agentic AI"

prompts =[prompt1,prompt2,prompt3]

for prompt in prompts:
    message={
    "role":role,
    "content":prompt    
    }
    messages=[message]
    response= client.chat.completions.create(model=model, messages=messages,max_tokens=50)
    usage=response.usage
    print(f"Prompt : {prompt} --> usage_token : {usage.prompt_tokens} completion_token: {usage.completion_tokens} = {usage.prompt_tokens+usage.completion_tokens} finish Reason: {response.choices[0].finish_reason}")
