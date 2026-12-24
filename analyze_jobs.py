
import pandas as pd
from data_loader import CSV_PATH, load_job_dataframe

raw_df = pd.read_csv(CSV_PATH)
df = load_job_dataframe()

print("=" * 50)
print("       CareerMatch AI - Job Market Analysis")
print("=" * 50)

print("\n1. Dataset Overview")

print("Original Records:", len(raw_df))
print("Cleaned Records:", len(df))
print("Removed Records:", len(raw_df) - len(df))
print("Dataset Shape:", df.shape)

print("\n2. First Five Records")
print(df.head())

print("\n3. Missing Values in Original Dataset")
print(raw_df.isnull().sum())

print("\n4. Duplicate Job IDs")
print(raw_df.duplicated(subset=["id"]).sum())

print("\n5. Jobs by Location")
print(df["location"].value_counts())

print("\n6. Jobs by Domain")
print(df["domain"].value_counts())

print("\n7. Most Demanded Skills")

all_skills = df["skills"].explode()

all_skills = all_skills.str.strip().str.lower()

all_skills = all_skills[all_skills != ""]

skill_counts = all_skills.value_counts()

print(skill_counts)

print("\n8. Data Analytics Internships")

analytics_jobs = df[
    df["domain"] == "Data Analytics"
]

print(
    analytics_jobs[
        ["title", "company", "location"]
    ].to_string(index=False)
)

print("\n9. Export Skill Analysis")

skill_counts.rename_axis("skill").reset_index(
    name="job_count"
).to_csv(
    CSV_PATH.parent / "skill_demand.csv",
    index=False
)

print("Skill analysis saved to skill_demand.csv")
