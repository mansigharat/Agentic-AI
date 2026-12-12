# 1. Upload a resume in PDF or Word format.
# 2. Ask the HR to provide a list of required skills, experience, and projects.
# 3. Extract the relevant skills, experience, and projects from the resume.
# 4. Compare the extracted information with the HR's requirements.
# 5. Generate a matching percentage to show how well the candidate's profile matches the requirements.

from groq import Groq
from pypdf import PdfReader
import os
from pprint import pprint
import json
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("Where is api key bro???")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"

class Resume(BaseModel):
    skills : str = Field()
    experience: int = Field(
    ge=0,
    le=35,
    description="Number of years of professional work experience. Return 0 if no professional experience is mentioned."
)
    projects : str
    percentage : int = Field(ge=0,le=100)

schema = Resume.model_json_schema()

response_format={
    "type" : "json_object"
}

hr_requirements = """
AI Engineer Requirements
1. Skills:
- Programming: Python, SQL
- Backend: Django, FastAPI, REST APIs
- AI/ML: Machine Learning, Deep Learning, NLP
- Generative AI: LLMs, Prompt Engineering, RAG, LangChain, LangGraph
- Tools: Git, GitHub, Docker, Vector Databases
2. Experience:
- Building AI-powered applications.
- Integrating LLM APIs into applications.
- Developing REST APIs and backend services.
- Building AI agents and RAG pipelines.
- Working with databases and vector search.
"""

system_prompt = f"""
You are an AI Resume Screening Assistant.

Your tasks:

1. Extract skills, experience, and projects from the resume.
2. Compare them with the HR requirements.
3. Identify matching and missing skills.
4. Evaluate relevant experience.
5. Compare the candidate's projects with the required projects.
6. Calculate an overall matching percentage.

Scoring criteria:
- Skills: 40%
- Experience: 30%
- Projects: 30%

Calculate the percentage based on the actual evidence
available in the resume.

Do not invent skills, experience, or projects.
Do not assume that a candidate has experience just because
they mention a technology.

HR Requirements:
{hr_requirements}

Return the output in valid JSON format only.
Follow this JSON schema strictly:
{schema}

Do not include explanations outside the JSON.
"""

system_message = {
    "role" : "system",
    "content" : system_prompt
}

reader = PdfReader(r"resumes\Juilee_Gund_Cybersecurity_Resume.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text()


prompt=f"""
    Extract the relevant skills, experience, and projects from the resume text.{text}"""

message={
    "role":"user",
    "content":prompt
}

messages=[system_message,message]

response= client.chat.completions.create(model=model, messages=messages, response_format= response_format)

result = response.choices[0].message.content

ticket = Resume.model_validate_json(result)

pprint(ticket.model_dump())

