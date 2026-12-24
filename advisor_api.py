
from fastapi import APIRouter, HTTPException

from pydantic import BaseModel, Field

from database import load_jobs

from resume_parser import (
    extract_skills,
    get_known_skills
)

from text_matcher import rank_jobs_by_text

from advisor import (
    generate_career_advice,
    AdvisorError
)


router = APIRouter(
    tags=["AI Career Advisor"]
)


class AdvisorRequest(BaseModel):

    resume_text: str = Field(
        min_length=1,
        max_length=30000
    )

    allow_external: bool = False


@router.post("/advisor")
def career_advisor(request: AdvisorRequest):

    # 1. Validate candidate input

    if not request.resume_text.strip():

        raise HTTPException(
            status_code=422,
            detail="Resume text cannot be empty."
        )

    # 2. Retrieve jobs from SQLite

    jobs = load_jobs()

    # 3. Extract candidate skills

    known_skills = get_known_skills(jobs)

    skills = extract_skills(
        request.resume_text,
        known_skills
    )

    # 4. Generate recommendations

    recommendations = rank_jobs_by_text(
        request.resume_text,
        jobs,
        top_n=3,
        candidate_skills=skills
    )

    if not recommendations:

        return {
            "status": "no_matches",
            "message": "No relevant jobs found.",
            "extracted_skills": skills
        }

    # 5. Select the highest-ranked job

    best_job = recommendations[0]

    # 6. Create the base response

    result = {
        "extracted_skills": skills,
        "best_job": best_job,
        "recommendations": recommendations
    }

    # 7. Respect external processing choice

    if not request.allow_external:

        return {
            "status": "preview",
            **result,
            "ai_advice": None,
            "message": (
                "Recommendations generated locally. "
                "Enable allow_external to generate "
                "Gemini career advice."
            )
        }

    # 8. Generate AI career guidance

    try:

        ai_result = generate_career_advice(
            best_job
        )

    except AdvisorError as error:

        return {
            "status": "advisor_unavailable",
            **result,
            "ai_advice": None,
            "warning": str(error)
        }

    # 9. Return the complete result

    return {
        "status": "success",
        **result,
        "ai_advice": ai_result["advice"],
        "model": ai_result["model"],
        "token_usage": ai_result["usage"]
    }

