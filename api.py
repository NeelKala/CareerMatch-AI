
from fastapi import FastAPI, HTTPException
from collections import Counter
from database import load_jobs
from matcher import recommend_jobs
from schemas import RecommendationRequest
from resume_api import router as resume_router
from semantic_api import router as semantic_router
from vector_api import router as vector_router
from advisor_api import router as advisor_router
from rag_api import router as rag_router
from agent_api import router as agent_router

app = FastAPI(
    title="CareerMatch AI",
    description="Intelligent Job Recommendation API",
    version="1.0.0"
)


# 1. Home endpoint

@app.get("/")
def home():

    return {
        "message": "Welcome to CareerMatch AI",
        "status": "Running",
        "version": "1.0.0"
    }


# 2. Retrieve all jobs

@app.get("/jobs")
def get_jobs():

    jobs = load_jobs()

    return {
        "total_jobs": len(jobs),
        "jobs": jobs
    }


# 3. Search and filter jobs

@app.get("/jobs/search")
def search_jobs(
    keyword: str = "",
    location: str = "",
    domain: str = ""
):

    jobs = load_jobs()

    results = []

    for job in jobs:

        searchable_text = (
            job["title"] + " " +
            job["company"] + " " +
            " ".join(job["skills"])
        ).lower()

        keyword_match = (
            keyword.strip().lower() in searchable_text
        )

        location_match = (
            not location.strip() or
            location.strip().lower() ==
            job["location"].lower()
        )

        domain_match = (
            not domain.strip() or
            domain.strip().lower() ==
            job["domain"].lower()
        )

        if keyword_match and location_match and domain_match:
            results.append(job)

    return {
        "total_results": len(results),
        "jobs": results
    }


# 4. Retrieve a specific job

@app.get("/jobs/{job_id}")
def get_job(job_id: str):

    jobs = load_jobs()

    for job in jobs:

        if str(job["id"]) == job_id:
            return job

    raise HTTPException(
        status_code=404,
        detail="Job not found"
    )


# 5. Generate recommendations

@app.post("/recommend")
def recommend(request: RecommendationRequest):

    jobs = load_jobs()

    recommendations = recommend_jobs(
        request.skills,
        jobs,
        top_n=request.top_n
    )

    return {
        "candidate_skills": request.skills,
        "total_recommendations": len(recommendations),
        "recommendations": recommendations
    }


# 6. Job market analytics

@app.get("/analytics")
def analytics():

    jobs = load_jobs()

    location_counts = Counter(
        job["location"] for job in jobs
    )

    domain_counts = Counter(
        job["domain"] for job in jobs
    )

    all_skills = []

    for job in jobs:

        unique_skills = {
            skill.strip().lower()
            for skill in job["skills"]
            if skill.strip()
        }

        all_skills.extend(unique_skills)

    skill_counts = Counter(all_skills)

    return {
        "total_jobs": len(jobs),
        "jobs_by_location": dict(location_counts),
        "jobs_by_domain": dict(domain_counts),
        "top_skills": dict(skill_counts.most_common(10))
    }

app.include_router(resume_router)
app.include_router(semantic_router)
app.include_router(vector_router)
app.include_router(advisor_router)
app.include_router(rag_router)
app.include_router(agent_router)