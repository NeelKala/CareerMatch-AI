from fastapi import APIRouter, HTTPException

from pydantic import BaseModel, Field

from agent import run_agent, AgentError


router = APIRouter(
    prefix="/agent",
    tags=["AI Agent"]
)


class AgentRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    skills: list[str] = Field(
        default_factory=list,
        max_length=50
    )


@router.post("/ask")
def ask_agent(request: AgentRequest):

    try:

        return run_agent(
            question=request.question,
            skills=request.skills
        )

    except AgentError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        ) from error