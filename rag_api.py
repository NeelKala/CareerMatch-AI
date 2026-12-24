
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from rag import (
    retrieve_context,
    generate_rag_answer,
    RAGError
)


router = APIRouter(
    tags=["RAG Career Assistant"]
)


class RAGRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    profile_text: str = Field(
        default="",
        max_length=30000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    backend: Literal[
        "lexical", "local", "hosted"
    ] = "lexical"

    storage: Literal[
        "sqlite", "chroma"
    ] = "sqlite"

    location: str = ""

    domain: str = ""

    allow_external: bool = False


@router.post("/rag/ask")
def ask_career_assistant(request: RAGRequest):

    if not request.question.strip():

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    if (
        request.backend == "hosted"
        and not request.allow_external
    ):

        raise HTTPException(
            status_code=400,
            detail="External processing permission required."
        )

    # Step 1: Retrieval

    result = retrieve_context(

        question=request.question,

        profile_text=request.profile_text,

        backend=request.backend,

        storage=request.storage,

        top_k=request.top_k,

        location=request.location,

        domain=request.domain
    )

    sources = result["sources"]

    if not sources:

        return {
            "status": "no_context",
            **result,
            "answer": None,
            "message": "No relevant job records were found."
        }

    # Step 2: Allow retrieval-only testing

    if not request.allow_external:

        return {
            "status": "retrieval_only",
            **result,
            "answer": None
        }

    # Step 3: Context augmentation and generation

    try:

        generated = generate_rag_answer(

            request.question,

            result["candidate_skills"],

            sources
        )

    except RAGError as error:

        return {
            "status": "generation_unavailable",
            **result,
            "answer": None,
            "generation_warning": str(error)
        }

    # Step 4: Return answer and evidence

    return {
        "status": "success",
        **result,
        "answer": generated["answer"],
        "model": generated["model"],
        "token_usage": generated["usage"]
    }
