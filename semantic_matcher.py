
import os
import json

from functools import lru_cache
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from text_matcher import (
    build_job_document,
    cosine_similarity,
    rank_with_scores
)


LOCAL_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

HOSTED_MODEL = "gemini-embedding-2"


class EmbeddingError(RuntimeError):
    pass


# 1. Load the pretrained model

@lru_cache(maxsize=1)
def get_model():

    try:

        from sentence_transformers import (
            SentenceTransformer
        )

        model = SentenceTransformer(
            LOCAL_MODEL,
            device="cpu"
        )

        return model

    except Exception as error:

        raise EmbeddingError(
            "Unable to load the local embedding model. "
            "Check your installation or Windows policy."
        ) from error


# 2. Generate local embeddings

def local_embeddings(texts):

    model = get_model()

    try:

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings.tolist()

    except Exception as error:

        raise EmbeddingError(
            "Local embedding generation failed."
        ) from error


# 3. Generate hosted embeddings using HTTP

def hosted_embedding(text):

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:

        raise EmbeddingError(
            "GEMINI_API_KEY is not configured."
        )

    url = (
        "https://generativelanguage.googleapis.com"
        f"/v1beta/models/{HOSTED_MODEL}:embedContent"
    )

    payload = {
        "model": f"models/{HOSTED_MODEL}",
        "content": {
            "parts": [{"text": text}]
        }
    }

    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        },
        method="POST"
    )

    try:

        with urlopen(request, timeout=60) as response:

            result = json.loads(response.read())

        return result["embedding"]["values"]

    except HTTPError as error:

        raise EmbeddingError(
            f"Embedding API returned HTTP {error.code}."
        ) from error

    except (
        URLError, TimeoutError,
        ValueError, KeyError
    ) as error:

        raise EmbeddingError(
            "Unable to retrieve hosted embeddings."
        ) from error


# 4. Calculate semantic similarity

def calculate_semantic_similarity(
    resume_text,
    jobs,
    backend="local"
):

    if not jobs:
        return []

    documents = [
        build_job_document(job)
        for job in jobs
    ]

    if backend == "local":

        embeddings = local_embeddings(
            [resume_text] + documents
        )

        resume_embedding = embeddings[0]

        job_embeddings = embeddings[1:]

    elif backend == "hosted":

        resume_embedding = hosted_embedding(
            "task: search result | query: "
            + resume_text
        )

        job_embeddings = [
            hosted_embedding(
                f"title: {job['title']} | text: "
                + document
            )
            for job, document in zip(jobs, documents)
        ]

    else:

        raise ValueError(
            "Unknown embedding backend."
        )

    similarities = [
        cosine_similarity(
            resume_embedding,
            job_embedding
        )
        for job_embedding in job_embeddings
    ]

    return similarities


# 5. Semantic hybrid ranking

def rank_jobs_by_semantic(
    resume_text,
    jobs,
    top_n=3,
    backend="local"
):

    similarities = calculate_semantic_similarity(
        resume_text,
        jobs,
        backend
    )

    return rank_with_scores(
        resume_text,
        jobs,
        similarities,
        top_n=top_n,
        method=f"semantic_{backend}"
    )
