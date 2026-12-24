
import sqlite3
import json
import hashlib
import argparse

from pathlib import Path
from contextlib import closing

from database import load_jobs

from semantic_matcher import (
    local_embeddings,
    hosted_embedding,
    LOCAL_MODEL,
    HOSTED_MODEL,
    EmbeddingError
)

from text_matcher import (
    build_job_document,
    cosine_similarity,
    rank_with_scores
)

from resume_parser import (
    extract_skills,
    get_known_skills
)


BASE_DIR = Path(__file__).resolve().parent

VECTOR_DB = BASE_DIR / "job_vectors.db"

CHROMA_PATH = BASE_DIR / "chroma_data"


class VectorStoreError(RuntimeError):
    pass


# 1. Identify the current dataset and model

def get_index_key(jobs, backend):

    model_name = (
        LOCAL_MODEL if backend == "local"
        else HOSTED_MODEL
    )

    records = [
        {
            "job": job,
            "document": build_job_document(job)
        }
        for job in sorted(
            jobs, key=lambda j: str(j["id"])
        )
    ]

    data = json.dumps(
        {
            "backend": backend,
            "model": model_name,
            "format_version": 1,
            "records": records
        },
        sort_keys=True
    )

    return hashlib.sha256(
        data.encode("utf-8")
    ).hexdigest()


# 2. Generate document embeddings

def embed_jobs(jobs, backend):

    documents = [
        build_job_document(job)
        for job in jobs
    ]

    if backend == "local":

        return local_embeddings(documents)

    if backend == "hosted":

        return [
            hosted_embedding(
                f"title: {job['title']} | text: {doc}"
            )
            for job, doc in zip(jobs, documents)
        ]

    raise ValueError("Invalid embedding backend.")


# 3. Generate a query embedding

def embed_query(text, backend):

    if backend == "local":

        return local_embeddings([text])[0]

    if backend == "hosted":

        return hosted_embedding(
            "task: search result | query: " + text
        )

    raise ValueError("Invalid embedding backend.")


# 4. Create the persistent SQLite vector table

def create_vector_database():

    with closing(
        sqlite3.connect(VECTOR_DB)
    ) as conn, conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS job_embeddings (
                index_key TEXT NOT NULL,
                job_id TEXT NOT NULL,
                embedding TEXT NOT NULL,
                PRIMARY KEY (index_key, job_id)
            )
        """)


# 5. Load previously stored embeddings

def load_saved_vectors(index_key):

    create_vector_database()

    with closing(
        sqlite3.connect(VECTOR_DB)
    ) as conn:

        rows = conn.execute("""
            SELECT job_id, embedding
            FROM job_embeddings
            WHERE index_key = ?
        """, (index_key,)).fetchall()

    return {
        job_id: json.loads(embedding)
        for job_id, embedding in rows
    }


# 6. Save job embeddings

def save_vectors(index_key, jobs, embeddings):

    records = [
        (
            index_key,
            str(job["id"]),
            json.dumps(vector)
        )
        for job, vector in zip(
            jobs, embeddings, strict=True
        )
    ]

    with closing(
        sqlite3.connect(VECTOR_DB)
    ) as conn, conn:

        conn.executemany("""
            INSERT OR REPLACE INTO job_embeddings
            (index_key, job_id, embedding)
            VALUES (?, ?, ?)
        """, records)


# 7. Optional ChromaDB collection

def get_chroma_collection(index_key):

    try:

        import chromadb

        client = chromadb.PersistentClient(
            path=str(CHROMA_PATH)
        )

        collection = client.get_or_create_collection(
            name="jobs_" + index_key[:40],
            embedding_function=None,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )

        return collection

    except Exception as error:

        raise VectorStoreError(
            "ChromaDB is unavailable. "
            "Use SQLite storage instead."
        ) from error


# 8. Build the vector index

def build_index(
    backend="local",
    storage="sqlite"
):

    jobs = load_jobs()

    if not jobs:
        raise VectorStoreError("No jobs available.")

    index_key = get_index_key(jobs, backend)

    saved_vectors = load_saved_vectors(index_key)

    expected_ids = {
        str(job["id"]) for job in jobs
    }

    if set(saved_vectors) == expected_ids:

        print("Reusing previously saved embeddings.")

    else:

        print("Generating job embeddings...")

        embeddings = embed_jobs(jobs, backend)

        save_vectors(
            index_key,
            jobs,
            embeddings
        )

        saved_vectors = load_saved_vectors(
            index_key
        )

    if storage == "chroma":

        collection = get_chroma_collection(
            index_key
        )

        collection.upsert(

            ids=[
                str(job["id"]) for job in jobs
            ],

            embeddings=[
                saved_vectors[str(job["id"])]
                for job in jobs
            ],

            documents=[
                build_job_document(job)
                for job in jobs
            ],

            metadatas=[
                {
                    "title": job["title"],
                    "company": job["company"],
                    "location": job["location"].lower(),
                    "domain": job["domain"].lower()
                }
                for job in jobs
            ]
        )

        print("ChromaDB collection created.")

    first_vector = next(
        iter(saved_vectors.values())
    )

    return {
        "total_jobs": len(jobs),
        "embedding_dimensions": len(first_vector),
        "backend": backend,
        "storage": storage
    }


# 9. Retrieve relevant jobs

def retrieve_jobs(
    query,
    jobs,
    backend="local",
    storage="sqlite",
    top_k=5,
    location="",
    domain=""
):

    if not jobs:
        return []

    index_key = get_index_key(jobs, backend)

    saved_vectors = load_saved_vectors(index_key)

    expected_ids = {
        str(job["id"]) for job in jobs
    }

    if set(saved_vectors) != expected_ids:

        raise VectorStoreError(
            "Vector index is missing or outdated. "
            "Run vector_store.py to rebuild it."
        )

    filtered_jobs = [

        job for job in jobs

        if (
            not location.strip()
            or job["location"].lower()
            == location.strip().lower()
        )

        and (
            not domain.strip()
            or job["domain"].lower()
            == domain.strip().lower()
        )
    ]

    if not filtered_jobs:
        return []

    query_vector = embed_query(
        query, backend
    )

    # SQLite exact similarity search

    if storage == "sqlite":

        results = []

        for job in filtered_jobs:

            job_vector = saved_vectors[
                str(job["id"])
            ]

            score = cosine_similarity(
                query_vector,
                job_vector
            )

            results.append((job, score))

        results.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return results[:top_k]

    # ChromaDB similarity search

    collection = get_chroma_collection(
        index_key
    )

    if collection.count() != len(jobs):

        raise VectorStoreError(
            "ChromaDB index is incomplete. "
            "Build the ChromaDB index first."
        )

    filters = []

    if location.strip():

        filters.append({
            "location": location.strip().lower()
        })

    if domain.strip():

        filters.append({
            "domain": domain.strip().lower()
        })

    query_options = {}

    if len(filters) == 1:

        query_options["where"] = filters[0]

    elif len(filters) > 1:

        query_options["where"] = {
            "$and": filters
        }

    result = collection.query(

        query_embeddings=[query_vector],

        n_results=min(
            top_k, len(filtered_jobs)
        ),

        include=["distances"],

        **query_options
    )

    job_lookup = {
        str(job["id"]): job
        for job in filtered_jobs
    }

    matches = []

    for job_id, distance in zip(
        result["ids"][0],
        result["distances"][0]
    ):

        similarity = 1 - distance

        matches.append((
            job_lookup[job_id],
            similarity
        ))

    return matches


# 10. Hybrid recommendation using stored vectors

def recommend_from_index(
    query,
    backend="local",
    storage="sqlite",
    top_n=3,
    location="",
    domain=""
):

    jobs = load_jobs()

    # Retrieve a larger candidate pool

    candidates = retrieve_jobs(
        query,
        jobs,
        backend=backend,
        storage=storage,
        top_k=top_n * 3,
        location=location,
        domain=domain
    )

    candidate_jobs = [
        job for job, score in candidates
    ]

    similarities = [
        score for job, score in candidates
    ]

    skills = extract_skills(
        query,
        get_known_skills(jobs)
    )

    recommendations = rank_with_scores(
        query,
        candidate_jobs,
        similarities,
        top_n=top_n,
        candidate_skills=skills,
        method=f"semantic_{backend}"
    )

    return {
        "extracted_skills": skills,
        "retrieved_candidates": len(candidates),
        "recommendations": recommendations,
        "storage": storage,
        "embedding_backend": backend
    }


# 11. Command-line index builder

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["local", "hosted"],
        default="local"
    )

    parser.add_argument(
        "--storage",
        choices=["sqlite", "chroma"],
        default="sqlite"
    )

    args = parser.parse_args()

    try:

        result = build_index(
            backend=args.backend,
            storage=args.storage
        )

        print("\nVector index ready!")

        print(
            json.dumps(result, indent=4)
        )

    except (
        EmbeddingError,
        VectorStoreError
    ) as error:

        print("Error:", error)
