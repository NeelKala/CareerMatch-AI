
# from fastapi import (
#     APIRouter,
#     UploadFile,
#     File,
#     Form,
#     HTTPException
# )

# from pypdf.errors import PdfReadError

# from database import load_jobs
# from matcher import recommend_jobs
# from resume_parser import analyze_resume


# router = APIRouter(tags=["Resume Analysis"])

# MAX_FILE_SIZE = 5 * 1024 * 1024


# @router.post("/resume/analyze")
# def analyze_uploaded_resume(
#     file: UploadFile = File(...),
#     top_n: int = Form(3, ge=1, le=20)
# ):

#     # 1. Validate filename

#     filename = file.filename or ""

#     if not filename.lower().endswith(".pdf"):

#         raise HTTPException(
#             status_code=400,
#             detail="Please upload a PDF file."
#         )

#     # 2. Read uploaded file

#     file_bytes = file.file.read(MAX_FILE_SIZE + 1)

#     # 3. Validate file size

#     if not file_bytes:

#         raise HTTPException(
#             status_code=400,
#             detail="The uploaded file is empty."
#         )

#     if len(file_bytes) > MAX_FILE_SIZE:

#         raise HTTPException(
#             status_code=413,
#             detail="PDF size must not exceed 5 MB."
#         )

#     # 4. Check PDF file signature

#     if not file_bytes.startswith(b"%PDF-"):

#         raise HTTPException(
#             status_code=400,
#             detail="The file is not a valid PDF."
#         )

#     # 5. Load jobs from SQLite

#     jobs = load_jobs()

#     # 6. Analyze the resume

#     try:

#         resume_data = analyze_resume(
#             file_bytes,
#             jobs
#         )

#     except ValueError as error:

#         raise HTTPException(
#             status_code=422,
#             detail=str(error)
#         )

#     except (PdfReadError, OSError, NotImplementedError):

#         raise HTTPException(
#             status_code=422,
#             detail="Unable to read the PDF file."
#         )

#     # 7. Generate job recommendations

#     skills = resume_data["extracted_skills"]

#     recommendations = recommend_jobs(
#         skills,
#         jobs,
#         top_n=top_n
#     )

#     # 8. Return analysis and recommendations

#     return {
#         "filename": filename,
#         "resume_analysis": resume_data,
#         "total_recommendations": len(recommendations),
#         "recommendations": recommendations,
#         "message": (
#             "Resume analyzed successfully."
#             if skills else
#             "No known job skills were detected."
#         )
#     }



from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)

from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from database import load_jobs
from matcher import recommend_jobs

from resume_parser import (
    extract_pdf_text,
    preprocess_text,
    get_known_skills,
    extract_skills
)

from text_matcher import rank_jobs_by_text


router = APIRouter(tags=["Resume Analysis"])

MAX_FILE_SIZE = 5 * 1024 * 1024


# Request model for direct text matching

class TextMatchRequest(BaseModel):

    resume_text: str = Field(
        min_length=1,
        max_length=50000
    )

    top_n: int = Field(
        default=3,
        ge=1,
        le=20
    )


# Common analysis function

def build_analysis(resume_text, top_n):

    jobs = load_jobs()

    known_skills = get_known_skills(jobs)

    skills = extract_skills(
        resume_text,
        known_skills
    )

    basic_recommendations = recommend_jobs(
        skills,
        jobs,
        top_n=top_n
    )

    hybrid_recommendations = rank_jobs_by_text(
        resume_text,
        jobs,
        top_n=top_n,
        candidate_skills=skills
    )

    return {

        "resume_analysis": {
            "extracted_skills": skills,
            "total_skills": len(skills),
            "word_count": len(
                preprocess_text(resume_text).split()
            )
        },

        "total_recommendations": len(
            basic_recommendations
        ),

        "recommendations": basic_recommendations,

        "total_hybrid_recommendations": len(
            hybrid_recommendations
        ),

        "hybrid_recommendations":
            hybrid_recommendations,

        "message": "Resume analyzed successfully."
    }


# 1. Direct resume text matching

@router.post("/resume/match-text")
def match_resume_text(request: TextMatchRequest):

    if not request.resume_text.strip():

        raise HTTPException(
            status_code=422,
            detail="Resume text cannot be empty."
        )

    return build_analysis(
        request.resume_text,
        request.top_n
    )


# 2. PDF resume upload and hybrid matching

@router.post("/resume/analyze")
def analyze_uploaded_resume(

    file: UploadFile = File(...),

    top_n: int = Form(3, ge=1, le=20)

):

    filename = file.filename or ""

    if not filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    file_bytes = file.file.read(
        MAX_FILE_SIZE + 1
    )

    if not file_bytes:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="PDF size must not exceed 5 MiB."
        )

    if not file_bytes.startswith(b"%PDF-"):

        raise HTTPException(
            status_code=400,
            detail="The file is not a valid PDF."
        )

    try:

        resume_text = extract_pdf_text(file_bytes)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except (PdfReadError, OSError, NotImplementedError):

        raise HTTPException(
            status_code=422,
            detail="Unable to read the PDF file."
        )

    result = build_analysis(
        resume_text,
        top_n
    )

    return {
        "filename": filename,
        **result
    }
