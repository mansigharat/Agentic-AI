import os
from time import sleep

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Api key is not found")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"

JD = """
We are hiring a Backend Python Developer.

Requirements:
- Strong Python
- FastAPI or Django
- PostgreSQL
- Docker
- AWS
- REST APIs
- 0-2 years of experience
"""

RESUME = """
Name: Manasi Gharat
Experience: 1 year experience as data analyst

Skills: python, numpy, pandas, power BI, excel, MySQL, git, Docker, fast api

Projects:
Built a food delivery backend using Fast api and mysql
Deployed applications using Docker
"""


def ask_llm(system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    # temperature=0 makes the answers more consistent between runs
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content


def step1_res_extract(resume):
    # extract skills and experience from the resume
    system_prompt = """
        You are a professional HR assistant. From the candidate's resume, extract:
        1. Skills (including technologies used in projects)
        2. Total years of professional experience

        Only return these two items, no other information.
        Do not invent any skills or experience.
    """
    user_prompt = f"Extract skills and experience from this resume:\n{resume}"
    return ask_llm(system_prompt, user_prompt)


def step2_jd_extract(jd_text):
    # extract requirements from the job description
    system_prompt = """
        You are a professional HR assistant. Extract the required skills and the
        required experience from the job description.

        Keep alternatives exactly as written. For example, "FastAPI or Django"
        must stay as ONE line, not two separate lines.

        Return one requirement per line. Do not invent anything.
    """
    user_prompt = f"Extract requirements from this JD:\n{jd_text}"
    return ask_llm(system_prompt, user_prompt)


def step3_match(candidate, jd):
    # compare candidate with JD and score
    system_prompt = """
        You are a professional HR assistant. Compare the candidate with the JD.

        Rules:
        - If a requirement says "A or B", having either one counts as a match.
        - The experience requirement is matched if the candidate's years fall
          within the required range.
        - Score = (matched requirements / total requirements) * 100, rounded.
        - Do not add bonus points for extra skills.
        - List each requirement as MATCHED or MISSING.
        - End with exactly two lines:
          Score: <number>/100
          Verdict: <one short line saying whether the candidate is a good fit>
    """
    user_prompt = f"""
JD requirements:
{jd}

Candidate profile:
{candidate}
"""
    return ask_llm(system_prompt, user_prompt)


candidate = step1_res_extract(RESUME)
print("Step 1")
print("Candidate :", candidate)
sleep(2)

jd = step2_jd_extract(JD)
print("\nStep 2")
print("JD :", jd)
sleep(2)

score = step3_match(candidate, jd)
print("\nStep 3")
print("Result :", score)