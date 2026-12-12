
import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document


# ==========================================
# 1. SETUP
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESUME_FOLDER = BASE_DIR / "resumes"

load_dotenv(BASE_DIR / ".env")

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-120b"


def call_llm(messages, schema):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("LLM returned an empty response")

    return schema.model_validate_json(content)


# ==========================================
# 2. JOB DESCRIPTION
# ==========================================

job_description = """
Description

Do you want to solve real customer problems through
innovative technology? Do you enjoy working on scalable
services in a collaborative team environment?

At Amazon, we hire the best minds in technology to innovate
and build on behalf of our customers.

Our Software Development Engineers (SDEs) use modern
technology to solve complex problems. We seek individuals
passionate about creating new products, features, and services.

Key job responsibilities:

- Collaborate with experienced teams to design, build,
  and operate innovative products and services.
- Design and develop scalable solutions using cloud-native
  architectures and microservices.
- Participate in code reviews and technical documentation.
- Build resilient distributed systems.
- Leverage GenAI and AI-powered tools.
- Write clean, maintainable code.
- Work in an agile environment using CI/CD principles.
- Monitor, troubleshoot, and resolve production issues.

Basic Qualifications:

- Experience with at least one programming language:
  Java, Python, C++, C#, Go, Rust, or TypeScript.
- Experience with data structures, basic algorithms,
  and/or object-oriented design principles.
- Bachelor's degree in Computer Science, Computer
  Engineering, Data Science, Information Systems,
  or a related STEM field.
- Must be 18 years of age or older.

Preferred Qualifications:

- Previous technical internship or demonstrated project experience.
- AI development tools.
- Cloud platforms, preferably AWS.
- SQL and NoSQL databases.
- Open-source contributions.
- Version control systems.
- Debugging and troubleshooting.
- Basic understanding of SDLC.
- Problem-solving and analytical skills.
- Written and verbal communication skills.
"""


# ==========================================
# 3. JOB DESCRIPTION PYDANTIC MODEL
# ==========================================

class JobD(BaseModel):
    role: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    minimum_experience: float | None = None
    education_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


jobd_schema = JobD.model_json_schema()

job_system_prompt = f"""
You are an expert HR assistant.

Extract structured information from the job description.

Return valid JSON only.

Follow this schema:
{jobd_schema}

Rules:
1. Extract the actual job role.
2. Separate required and preferred skills.
3. Extract minimum years of experience only if explicitly mentioned.
4. If minimum experience is not mentioned, return null.
5. If a list has no information, return an empty list.
6. Do not invent information.
"""

job_messages = [
    {
        "role": "system",
        "content": job_system_prompt
    },
    {
        "role": "user",
        "content": f"Analyze this job description:\n{job_description}"
    }
]

job = call_llm(job_messages, JobD)

print("\nJOB DESCRIPTION ANALYSIS")
print(job.model_dump())


# ==========================================
# 4. RESUME PYDANTIC MODELS
# ==========================================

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


# ==========================================
# 5. RESUME PARSER
# ==========================================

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

    return call_llm(messages, Resume)


# ==========================================
# 6. RESUME FILE READING
# ==========================================

def read_pdf(file_path):

    reader = PdfReader(str(file_path))

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def read_docx(file_path):

    document = Document(str(file_path))

    text = ""

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"

    return text


def read_resume(file_path):

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return read_pdf(file_path)

    elif suffix == ".docx":
        return read_docx(file_path)

    else:
        raise ValueError("Unsupported file type")


# ==========================================
# 7. MATCHING RESULT MODEL
# ==========================================

class MatchResult(BaseModel):

    candidate_name: str

    matching_skills: list[str] = Field(default_factory=list)

    missing_important_skills: list[str] = Field(
        default_factory=list
    )

    experience_requirement_met: bool | None = None

    # Each score has a fixed maximum.
    skills_score: int = Field(ge=0, le=30)
    fundamentals_score: int = Field(ge=0, le=20)
    projects_score: int = Field(ge=0, le=20)
    experience_score: int = Field(ge=0, le=15)
    cloud_sdlc_score: int = Field(ge=0, le=10)
    education_score: int = Field(ge=0, le=5)

    score_explanation: str

    final_verdict: str


# ==========================================
# 8. FINAL CANDIDATE MATCHING
# ==========================================

def final_score(job, resume):

    match_schema = MatchResult.model_json_schema()

    prompt = f"""
You are an experienced technical recruiter.

Compare the candidate's resume with the job description.

JOB DESCRIPTION:
{job.model_dump_json(indent=2)}

CANDIDATE RESUME:
{resume.model_dump_json(indent=2)}

Return valid JSON matching this schema:

{match_schema}

SCORING RUBRIC:

1. Skills: maximum 30 points.
   Evaluate programming languages, technical skills,
   and relevant tools.

2. Fundamentals: maximum 20 points.
   Evaluate data structures, algorithms, OOP,
   and problem-solving evidence.

3. Projects: maximum 20 points.
   Evaluate the relevance and quality of demonstrated
   technical projects.

4. Experience: maximum 15 points.
   Evaluate relevant internships and professional work.
   Personal projects should be evaluated under Projects,
   not counted as professional experience.

5. Cloud and SDLC: maximum 10 points.
   Evaluate cloud platforms, databases, version control,
   CI/CD, SDLC, debugging, and related tools.

6. Education: maximum 5 points.
   Evaluate whether the candidate's education meets
   the stated education requirements.

IMPORTANT RULES:

- Never invent candidate skills or experience.
- Give credit only for evidence in the resume.
- Do not assume a skill is missing if the resume
  simply does not explicitly mention it.
- A preferred qualification should not be treated
  as a mandatory requirement.
- Do not penalize the candidate for lacking a minimum
  number of years when the job description does not
  specify one.
- If minimum experience is null, return null for
  experience_requirement_met.
- Otherwise, compare the candidate's total professional
  experience with the stated minimum.
- Return scores within the specified maximums.
- Explain the score briefly.
- The candidate_name must match the parsed resume.
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    return call_llm(messages, MatchResult)


# ==========================================
# 9. PROCESS MULTIPLE RESUMES
# ==========================================

all_results = []

if not RESUME_FOLDER.exists():
    raise FileNotFoundError(
        f"Resume folder not found: {RESUME_FOLDER}"
    )

resume_files = [
    file_path
    for file_path in RESUME_FOLDER.iterdir()
    if file_path.is_file()
    and file_path.suffix.lower() in [".pdf", ".docx"]
]

if not resume_files:
    raise ValueError("No PDF or DOCX resumes found in resumes folder")


for file_path in resume_files:

    print("\n" + "=" * 50)
    print("Processing:", file_path.name)
    print("=" * 50)

    try:
        resume_text = read_resume(file_path)

        if not resume_text.strip():
            print("Skipped: No readable text found.")
            continue

        # LLM call 1: Parse resume
        parsed_resume = parse_resume(resume_text)

        print("\nRESUME DETAILS")
        print(parsed_resume.model_dump())

        time.sleep(2)

        # LLM call 2: Match resume with job
        result = final_score(job, parsed_resume)

        # Calculate final score in Python
        total_score = (
            result.skills_score
            + result.fundamentals_score
            + result.projects_score
            + result.experience_score
            + result.cloud_sdlc_score
            + result.education_score
        )

        all_results.append({
            "name": result.candidate_name or file_path.stem,
            "file": file_path.name,
            "score": total_score,
            "details": result.model_dump()
        })

        print("\nMATCH RESULT")
        print("Candidate:", result.candidate_name)
        print("Score:", total_score, "%")
        print("Details:", result.model_dump())

        time.sleep(2)

    except Exception as error:
        print(f"Error processing {file_path.name}: {error}")


# ==========================================
# 10. SORT CANDIDATES
# ==========================================

if not all_results:
    print("\nNo resumes were successfully processed.")
    raise SystemExit


all_results.sort(
    key=lambda candidate: candidate["score"],
    reverse=True
)


# ==========================================
# 11. TOP 2 AND LOWEST 2 CANDIDATES
# ==========================================

top_2 = all_results[:2]

# Exclude top candidates to prevent overlap.
remaining_candidates = all_results[2:]

lowest_2 = remaining_candidates[-2:]


print("\n" + "=" * 50)
print("TOP 2 CANDIDATES")
print("=" * 50)

for candidate in top_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print("File:", candidate["file"])
    print("Details:", candidate["details"])


print("\n" + "=" * 50)
print("LOWEST 2 CANDIDATES")
print("=" * 50)

if not lowest_2:
    print("Not enough candidates to show a separate lowest group.")

for candidate in lowest_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print("File:", candidate["file"])
    print("Details:", candidate["details"])


# ==========================================
# 12. COMPLETE RANKING
# ==========================================

print("\n" + "=" * 50)
print("COMPLETE CANDIDATE RANKING")
print("=" * 50)

for rank, candidate in enumerate(all_results, start=1):

    print(
        f"{rank}. {candidate['name']} "
        f"- {candidate['score']}%"
    )
