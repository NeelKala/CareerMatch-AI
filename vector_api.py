
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from vector_store import (
    recommend_from_index,
    VectorStoreError
)

from semantic_matcher import EmbeddingError


router = APIRouter(tags=["Vector Search"])


class VectorSearchRequest(BaseModel):

    resume_text: str = Field(
        min_length=1,
        max_length=30000
    )

    top_n: int = Field(
        default=3,
        ge=1,
        le=20
    )

    backend: Literal["local", "hosted"] = "local"

    storage: Literal["sqlite", "chroma"] = "sqlite"

    location: str = ""

    domain: str = ""

    allow_external: bool = False


@router.post("/vector/search")
def vector_search(request: VectorSearchRequest):

    if not request.resume_text.strip():

        raise HTTPException(
            status_code=422,
            detail="Resume text cannot be empty."
        )

    if request.backend == "hosted" and not request.allow_external:

        raise HTTPException(
            status_code=400,
            detail="External processing permission required."
        )

    try:

        result = recommend_from_index(
            query=request.resume_text,
            backend=request.backend,
            storage=request.storage,
            top_n=request.top_n,
            location=request.location,
            domain=request.domain
        )

        return {
            "status": "success",
            **result
        }

    except VectorStoreError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        )

    except EmbeddingError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )
