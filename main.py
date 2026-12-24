# candidate_skills = ["Python", "SQL", "Pandas", "Excel"]

# job_skills = ["Python", "SQL", "Pandas", "Power BI", "Tableau"]

# print(candidate_skills)
# print(job_skills)

# candidate = set(candidate_skills)
# job = set(job_skills)python

# matching_skills = candidate.intersection(job)

# print("Matching skills:", matching_skills)

# match_score = (len(matching_skills) / len(job)) * 100

# print(f"Job Match: {match_score:.2f}%")

# missing_skills = job.difference(candidate)

# print("Missing Skills:", missing_skills)


# from jobs import jobs

# candidate_skills = ["Python", "SQL", "Pandas", "Excel"]

# candidate = set(candidate_skills)

# print("=" * 45)
# print("       Welcome to CareerMatch AI")
# print("=" * 45)

# print("Candidate Skills:", candidate_skills)

# for job in jobs:

#     required_skills = set(job["skills"])

#     matching_skills = candidate.intersection(required_skills)

#     missing_skills = required_skills.difference(candidate)

#     match_score = (
#         len(matching_skills) / len(required_skills)
#     ) * 100

#     print("\nJob Title:", job["title"])
#     print("Company:", job["company"])
#     print("Required Skills:", job["skills"])
#     print("Matching Skills:", matching_skills)
#     print("Missing Skills:", missing_skills)
#     print(f"Match Score: {match_score:.2f}%")
#     print("-" * 45)


# from jobs import jobs
# from matcher import recommend_jobs

# print("=" * 50)
# print("          Welcome to CareerMatch AI")
# print("=" * 50)

# user_input = input(
#     "Enter your skills separated by commas: "
# )



# candidate_skills = user_input.split(",")

# if not any(skill.strip() for skill in candidate_skills):

#     print("Please enter at least one valid skill.")

# else:

#     recommendations = recommend_jobs(
#         candidate_skills, jobs, top_n=3
#     )

#     if not recommendations:

#         print("No matching jobs found.")

#     else:

#         print("\nYour Top 3 Recommended Jobs")

#         for rank, job in enumerate(recommendations, start=1):

#             print("-" * 50)

#             print(f"Rank: {rank}")
#             print(f"Job Title: {job['title']}")
#             print(f"Company: {job['company']}")
#             print(f"Match Score: {job['score']:.2f}%")

#             print(
#                 "Matching Skills:",
#                 ", ".join(job["matching_skills"])
#             )

#             print(
#                 "Missing Skills:",
#                 ", ".join(job["missing_skills"]) or "None"
#             )



# from data_loader import load_jobs
# from matcher import recommend_jobs

# jobs = load_jobs()

# print("=" * 50)
# print("          Welcome to CareerMatch AI")
# print("=" * 50)

# print(f"Total Available Jobs: {len(jobs)}")

# user_input = input(
#     "Enter your skills separated by commas: "
# )

# candidate_skills = user_input.split(",")

# if not any(skill.strip() for skill in candidate_skills):

#     print("Please enter at least one valid skill.")

# else:

#     recommendations = recommend_jobs(
#         candidate_skills, jobs, top_n=3
#     )

#     if not recommendations:

#         print("No matching jobs found.")

#     else:

#         print("\nYour Top 3 Recommended Jobs")

#         for rank, job in enumerate(recommendations, start=1):

#             print("-" * 50)

#             print(f"Rank: {rank}")
#             print(f"Job Title: {job['title']}")
#             print(f"Company: {job['company']}")
#             print(f"Match Score: {job['score']:.2f}%")

#             print(
#                 "Matching Skills:",
#                 ", ".join(job["matching_skills"])
#             )

#             print(
#                 "Missing Skills:",
#                 ", ".join(job["missing_skills"]) or "None"
#             )



from database import load_jobs
from matcher import recommend_jobs

jobs = load_jobs()

print("=" * 50)
print("          Welcome to CareerMatch AI")
print("=" * 50)

print(f"Total Available Jobs: {len(jobs)}")

user_input = input(
    "Enter your skills separated by commas: "
)

candidate_skills = user_input.split(",")

if not any(skill.strip() for skill in candidate_skills):

    print("Please enter at least one valid skill.")

else:

    recommendations = recommend_jobs(
        candidate_skills, jobs, top_n=3
    )

    if not recommendations:

        print("No matching jobs found.")

    else:

        print("\nYour Top 3 Recommended Jobs")

        for rank, job in enumerate(recommendations, start=1):

            print("-" * 50)

            print(f"Rank: {rank}")
            print(f"Job Title: {job['title']}")
            print(f"Company: {job['company']}")
            print(f"Match Score: {job['score']:.2f}%")

            print(
                "Matching Skills:",
                ", ".join(job["matching_skills"])
            )

            print(
                "Missing Skills:",
                ", ".join(job["missing_skills"]) or "None"
            )

