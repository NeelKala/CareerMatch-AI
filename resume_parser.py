
import re
import unicodedata

from io import BytesIO
from pypdf import PdfReader


# Alternative names for common skills
SKILL_ALIASES = {
    "machine learning": [
        "ml",
        "machine-learning"
    ],
    "natural language processing": [
        "nlp"
    ],
    "nlp": [
        "natural language processing"
    ],
    "llm": [
        "large language model",
        "large language models",
        "llms"
    ],
    "power bi": [
        "powerbi",
        "power-bi"
    ],
    "excel": [
        "microsoft excel",
        "ms excel"
    ],
    "fastapi": [
        "fast api"
    ],
    "deep learning": [
        "deep-learning"
    ]
}


# 1. Extract text from PDF

def extract_pdf_text(file_bytes):

    pdf_file = BytesIO(file_bytes)

    reader = PdfReader(pdf_file)

    if reader.is_encrypted:
        raise ValueError(
            "Password-protected PDFs are not supported."
        )

    if len(reader.pages) > 10:
        raise ValueError(
            "Resume must contain at most 10 pages."
        )

    pages = []

    for page in reader.pages:

        page_text = page.extract_text() or ""

        pages.append(page_text)

    text = "\n".join(pages)

    if not text.strip():

        raise ValueError(
            "No readable text found in the PDF. "
            "Please upload a text-based resume."
        )

    return text


# 2. Clean and normalize text

def preprocess_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# 3. Build skill vocabulary from database

def get_known_skills(jobs):

    known_skills = set()

    for job in jobs:

        for skill in job["skills"]:

            cleaned_skill = preprocess_text(skill)

            if cleaned_skill:
                known_skills.add(cleaned_skill)

    return sorted(known_skills)


# 4. Extract skills using regular expressions

def extract_skills(text, known_skills):

    cleaned_text = preprocess_text(text)

    extracted_skills = set()

    for skill in known_skills:

        skill = preprocess_text(skill)

        if not skill:
            continue

        aliases = SKILL_ALIASES.get(skill, [])

        possible_names = [skill] + aliases

        for name in possible_names:

            pattern = (
                r"(?<!\w)" +
                re.escape(preprocess_text(name)) +
                r"(?!\w)"
            )

            if re.search(pattern, cleaned_text):

                extracted_skills.add(skill)

                break

    return sorted(extracted_skills)


# 5. Complete resume analysis pipeline

def analyze_resume(file_bytes, jobs):

    resume_text = extract_pdf_text(file_bytes)

    known_skills = get_known_skills(jobs)

    skills = extract_skills(
        resume_text,
        known_skills
    )

    return {
        "extracted_skills": skills,
        "total_skills": len(skills),
        "word_count": len(
            preprocess_text(resume_text).split()
        )
    }
