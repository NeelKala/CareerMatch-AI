
from typing import Literal

from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File,
    Form
)

from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from database import load_jobs

from resume_parser import (
    extract_pdf_text,
    extract_skills,
    get_known_skills
)

from semantic_matcher import (
    rank_jobs_by_semantic,
    EmbeddingError
)

from text_matcher import rank_jobs_by_text


router = APIRouter(tags=["Semantic Matching"])


class SemanticRequest(BaseModel):

    resume_text: str = Field(
        min_length=1,
        max_length=30000
    )

    top_n: int = Field(
        default=3, ge=1, le=20
    )

    backend: Literal[
        "local", "hosted"
    ] = "local"

    allow_external: bool = False


def generate_results(
    resume_text,
    top_n,
    backend
):

    jobs = load_jobs()

    skills = extract_skills(
        resume_text,
        get_known_skills(jobs)
    )

    lexical_results = rank_jobs_by_text(
        resume_text,
        jobs,
        top_n=top_n
    )

    try:

        semantic_results = rank_jobs_by_semantic(
            resume_text,
            jobs,
            top_n=top_n,
            backend=backend
        )

    except EmbeddingError as error:

        return {
            "status": "semantic_unavailable",
            "warning": str(error),
            "extracted_skills": skills,
            "semantic_recommendations": None,
            "lexical_recommendations": lexical_results
        }

    return {
        "status": "success",
        "embedding_backend": backend,
        "extracted_skills": skills,
        "semantic_recommendations": semantic_results,
        "lexical_recommendations": lexical_results
    }


@router.post("/semantic/match-text")
def match_text(request: SemanticRequest):

    if not request.resume_text.strip():

        raise HTTPException(
            status_code=422,
            detail="Resume text cannot be empty."
        )

    if (
        request.backend == "hosted"
        and not request.allow_external
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Hosted embeddings send text to Google. "
                "Use anonymized text and explicitly set "
                "allow_external to true."
            )
        )

    return generate_results(
        request.resume_text,
        request.top_n,
        request.backend
    )


@router.post("/semantic/analyze")
def analyze_pdf(
    file: UploadFile = File(...),
    top_n: int = Form(3, ge=1, le=20)
):

    filename = file.filename or ""

    if not filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Upload a PDF file."
        )

    max_size = 5 * 1024 * 1024

    file_bytes = file.file.read(max_size + 1)

    if len(file_bytes) > max_size:

        raise HTTPException(
            status_code=413,
            detail="PDF exceeds 5 MiB."
        )

    if not file_bytes.startswith(b"%PDF-"):

        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    try:

        resume_text = extract_pdf_text(file_bytes)

    except (
        ValueError, PdfReadError,
        OSError, NotImplementedError
    ):

        raise HTTPException(
            status_code=422,
            detail="Unable to extract readable PDF text."
        )

    # Uploaded resumes are processed locally only.

    result = generate_results(
        resume_text,
        top_n,
        backend="local"
    )

    return {
        "filename": filename,
        **result
    }
