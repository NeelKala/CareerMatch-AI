
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity

# from job_descriptions import JOB_DESCRIPTIONS
# from matcher import calculate_match

# from resume_parser import (
#     preprocess_text,
#     extract_skills,
#     get_known_skills
# )


# # 1. Convert job information into a text document

# def build_job_document(job):

#     description = job.get("description") or (
#         JOB_DESCRIPTIONS.get(job["title"], "")
#     )

#     document = " ".join([
#         job["title"],
#         job["domain"],
#         " ".join(job["skills"]),
#         description
#     ])

#     return preprocess_text(document)


# # 2. Calculate text similarity

# def calculate_text_similarity(resume_text, jobs):

#     if not jobs:
#         return []

#     job_documents = [
#         build_job_document(job)
#         for job in jobs
#     ]

#     vectorizer = TfidfVectorizer(
#         stop_words="english",
#         ngram_range=(1, 2)
#     )

#     analyzer = vectorizer.build_analyzer()

#     if not any(analyzer(doc) for doc in job_documents):
#         return [0.0] * len(jobs)

#     job_vectors = vectorizer.fit_transform(
#         job_documents
#     )

#     resume_vector = vectorizer.transform([
#         preprocess_text(resume_text)
#     ])

#     similarities = cosine_similarity(
#         resume_vector,
#         job_vectors
#     )[0]

#     return similarities.tolist()


# # 3. Hybrid recommendation engine

# def rank_jobs_by_text(
#     resume_text,
#     jobs,
#     top_n=3,
#     candidate_skills=None
# ):

#     if candidate_skills is None:

#         known_skills = get_known_skills(jobs)

#         candidate_skills = extract_skills(
#             resume_text,
#             known_skills
#         )

#     text_similarities = calculate_text_similarity(
#         resume_text,
#         jobs
#     )

#     recommendations = []

#     for job, similarity in zip(
#         jobs,
#         text_similarities
#     ):

#         skill_result = calculate_match(
#             candidate_skills,
#             job
#         )

#         skill_score = skill_result["score"]

#         text_score = float(similarity) * 100

#         hybrid_score = (
#             0.60 * skill_score +
#             0.40 * text_score
#         )

#         result = {
#             "id": job["id"],
#             "title": job["title"],
#             "company": job["company"],
#             "location": job["location"],
#             "domain": job["domain"],
#             "skill_score": skill_score,
#             "text_score": round(text_score, 2),
#             "hybrid_score": round(hybrid_score, 2),
#             "matching_skills": skill_result[
#                 "matching_skills"
#             ],
#             "missing_skills": skill_result[
#                 "missing_skills"
#             ]
#         }

#         if hybrid_score > 0:
#             recommendations.append(result)

#     recommendations.sort(
#         key=lambda job: job["hybrid_score"],
#         reverse=True
#     )

#     return recommendations[:top_n]


import math
import re

from collections import Counter

from job_descriptions import JOB_DESCRIPTIONS
from matcher import calculate_match

from resume_parser import (
    preprocess_text,
    extract_skills,
    get_known_skills
)


STOP_WORDS = {
    "a", "an", "the", "is", "am", "are",
    "and", "or", "of", "to", "in", "for",
    "with", "on", "at", "by", "this", "that"
}


def build_job_document(job):

    description = job.get("description") or (
        JOB_DESCRIPTIONS.get(job["title"], "")
    )

    return " ".join([
        job["title"],
        job["domain"],
        " ".join(job["skills"]),
        description
    ])


def tokenize(text):

    words = re.findall(
        r"\b\w+\b",
        preprocess_text(text)
    )

    words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    bigrams = [
        words[i] + " " + words[i + 1]
        for i in range(len(words) - 1)
    ]

    return words + bigrams


def cosine_similarity(a, b):

    dot_product = sum(
        x * y for x, y in zip(a, b, strict=True)
    )

    magnitude_a = math.sqrt(
        sum(x * x for x in a)
    )

    magnitude_b = math.sqrt(
        sum(y * y for y in b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (
        magnitude_a * magnitude_b
    )


def calculate_text_similarity(resume_text, jobs):

    if not jobs:
        return []

    documents = [
        tokenize(build_job_document(job))
        for job in jobs
    ]

    vocabulary = sorted({
        word
        for document in documents
        for word in document
    })

    if not vocabulary:
        return [0.0] * len(jobs)

    document_frequency = Counter()

    for document in documents:
        document_frequency.update(set(document))

    total_documents = len(documents)

    idf = {
        word: math.log(
            (1 + total_documents) /
            (1 + document_frequency[word])
        ) + 1
        for word in vocabulary
    }

    def vectorize(words):

        counts = Counter(words)

        return [
            counts[word] * idf[word]
            for word in vocabulary
        ]

    resume_vector = vectorize(
        tokenize(resume_text)
    )

    return [
        cosine_similarity(
            resume_vector,
            vectorize(document)
        )
        for document in documents
    ]


def rank_with_scores(
    resume_text,
    jobs,
    similarities,
    top_n=3,
    candidate_skills=None,
    method="tfidf"
):

    if candidate_skills is None:

        candidate_skills = extract_skills(
            resume_text,
            get_known_skills(jobs)
        )

    recommendations = []

    for job, similarity in zip(
        jobs, similarities, strict=True
    ):

        skill_result = calculate_match(
            candidate_skills, job
        )

        skill_score = skill_result["score"]

        # Convert similarity into a 0-100 ranking signal
        similarity_score = (
            max(0.0, min(1.0, float(similarity))) * 100
        )

        hybrid_score = (
            0.60 * skill_score +
            0.40 * similarity_score
        )

        result = {
            "id": job["id"],
            "title": job["title"],
            "company": job["company"],
            "location": job["location"],
            "domain": job["domain"],

            "skill_score": skill_score,

            "text_score": (
                round(similarity_score, 2)
                if method == "tfidf" else None
            ),

            "semantic_score": (
                round(similarity_score, 2)
                if method != "tfidf" else None
            ),

            "hybrid_score": round(hybrid_score, 2),

            "matching_skills":
                skill_result["matching_skills"],

            "missing_skills":
                skill_result["missing_skills"],

            "method": method
        }

        if hybrid_score > 0:
            recommendations.append(result)

    recommendations.sort(
        key=lambda job: job["hybrid_score"],
        reverse=True
    )

    return recommendations[:top_n]


def rank_jobs_by_text(
    resume_text,
    jobs,
    top_n=3,
    candidate_skills=None
):

    similarities = calculate_text_similarity(
        resume_text, jobs
    )

    return rank_with_scores(
        resume_text,
        jobs,
        similarities,
        top_n,
        candidate_skills,
        method="tfidf"
    )
