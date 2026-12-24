
import pandas as pd

from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "jobs.csv"


def load_job_dataframe():

    # Step 1: Load the CSV dataset
    df = pd.read_csv(CSV_PATH, dtype=str)

    # Step 2: Clean whitespace and empty values
    for column in df.columns:
        df[column] = df[column].str.strip()
        df[column] = df[column].replace("", pd.NA)

    # Step 3: Remove incomplete records
    df = df.dropna(
        subset=["id", "title", "company", "skills"]
    )

    # Step 4: Remove duplicate job IDs
    df = df.drop_duplicates(subset=["id"]).copy()

    # Step 5: Convert skill strings into lists
    df["skills"] = df["skills"].str.split(
        "|", regex=False
    )

    # Step 6: Reset row index
    df = df.reset_index(drop=True)

    return df


def load_jobs():

    df = load_job_dataframe()

    jobs = df.to_dict(orient="records")

    return jobs


