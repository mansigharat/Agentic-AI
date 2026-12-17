
from pathlib import Path
from pypdf import PdfReader
from fastapi import FastAPI
import os
import json
import time
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from docx import Document


load_dotenv(r"M:\Agentic_AI\.env")

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API Key not found!!")

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-120b"

app = FastAPI()


class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None

    total_experience_years: float | None = None

    skills: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

resume_schema = Resume.model_json_schema()

class ChatRequest(BaseModel):
    question : str
    

def parse_resume(resume_text):

    system_prompt = f"""
            You are an expert resume parser.

            Extract information from the resume based on its meaning,
            not only exact section headings.

            For example:
            - Experience
            - Professional Experience
            - Work History
            - Employment
            - Internships

            These may all contain relevant experience.

            Skills may appear in:
            - Skills section
            - Work experience
            - Internships
            - Projects

            Return valid JSON only.

            Follow this schema:
            {resume_schema}

            Rules:
            1. Do not invent information.
            2. If a single value is unavailable, return null.
            3. If a list has no information, return an empty list.
            4. Include internships inside experiences.
            5. Extract skills mentioned across the entire resume.
            6. Do not count personal projects or self-learning as
            professional work experience.
            7. Return total professional experience in years.
            8. If professional experience is not mentioned, return 0.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": f"Parse this resume:\n{resume_text}"
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"}
    )

    result = response.choices[0].message.content

    resume_data = json.loads(result)

    return Resume.model_validate(resume_data)


def read_pdf(file_path: Path):
    reader = PdfReader(file_path)

    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


@app.get("/")
def home():
    resume_text = read_pdf(Path("mansi-gharat-resume.pdf"))
    resume = parse_resume(resume_text)

    print(resume.model_dump_json(indent=2))

    return {
        "message": "Resume Passed",
        # "resume": resume.model_dump()
    }
