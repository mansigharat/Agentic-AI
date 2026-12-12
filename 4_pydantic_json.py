import os
from pprint import pprint
from pathlib import Path
from dotenv import load_dotenv
from groq  import Groq
from pydantic import BaseModel, EmailStr, Field
import json

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Api is not found")

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-120b"

class Ticket(BaseModel):
    name : str = Field(min_length=3, max_length=50)
    email : EmailStr
    issue : str = Field(min_length=5, max_length=1000)
    phone : str = Field(min_length=10)

schema =  Ticket.model_json_schema()

response_format = {
    "type":"json_object"
}

system_prompt = f"""
Extract the personal information from the customer ticket.

Return the output in valid JSON format only.
Follow this JSON schema strictly:
{schema}

Do not include any explanation outside the JSON.
"""

system_message = {
    "role" : "system",
    "content" : system_prompt
}


text = """Hello my name is Manasi. Yesterday i bought an iphone from your store 
          and now it's not working. 
          Please try to fix this problem and contact me on 
          my email: manasi@gmail.com and phone number : 9876543210. 
          Thanky you"""

prompt=f"""
            This is a customer ticket and please extract personal information from this
            {text}
        """

message={
    "role":"user",
    "content":prompt
}

messages=[system_message,message]

response= client.chat.completions.create(model=model, messages=messages, response_format= response_format)

result = response.choices[0].message.content

ticket = Ticket.model_validate_json(result)

pprint(ticket.model_dump())

