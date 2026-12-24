
def normalize_skills(skills):
    return {
        skill.strip().lower()
        for skill in skills
        if skill.strip()
    }


def calculate_match(candidate_skills, job):

    candidate = normalize_skills(candidate_skills)
    required = normalize_skills(job["skills"])

    matching = candidate.intersection(required)
    missing = required.difference(candidate)

    if len(required) == 0:
        score = 0
    else:
        score = (len(matching) / len(required)) * 100

    return {
        "title": job["title"],
        "company": job["company"],
        "matching_skills": sorted(matching),
        "missing_skills": sorted(missing),
        "score": round(score, 2)
    }


def recommend_jobs(candidate_skills, jobs, top_n=3):

    recommendations = []

    for job in jobs:

        result = calculate_match(candidate_skills, job)

        if result["score"] > 0:
            recommendations.append(result)

    recommendations.sort(
        key=lambda job: job["score"],
        reverse=True
    )

    return recommendations[:top_n]
