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

def llm_ans(prompt):
    message={
        "role" : "user",
        "content" : prompt
    }

    messages = [message]
    response= client.chat.completions.create(model=model, messages=messages)
    ans=response.choices[0].message.content
    return ans


bad_prompt="""

# ROLE :  You are a support assistant at a mobile/laptop company
#TASK : You have to classify the issue in a category
#CONSTAINTS : you have to classify the issue in one of three categoris namely billiing , technical and Product Return
#OUTPUT FORMAT : Your answer should be in one word only. the one word should be one of the categories given in constraints
#EXAMPLE : for instance if a user complain says he wants a refund then the category is Product Return
#FALLBACK : If the issue is unrealted to any of the categories mentioned in constraints, then the answer should ne OTHERS
this is user complaint:
My Keyboard have alot of damaged keys

"""


print(llm_ans(bad_prompt))