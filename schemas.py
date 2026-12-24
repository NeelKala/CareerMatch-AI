
from pydantic import BaseModel, Field, field_validator


class RecommendationRequest(BaseModel):

    skills: list[str] = Field(min_length=1)

    top_n: int = Field(default=3, ge=1, le=20)

    @field_validator("skills")
    @classmethod
    def validate_skills(cls, skills):

        cleaned_skills = [
            skill.strip()
            for skill in skills
            if skill.strip()
        ]

        if not cleaned_skills:
            raise ValueError(
                "Enter at least one valid skill."
            )

        return cleaned_skills
