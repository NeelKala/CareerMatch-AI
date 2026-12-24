
import sqlite3
from pathlib import Path
from contextlib import closing
from data_loader import load_job_dataframe

DB_PATH = Path(__file__).resolve().parent / "careermatch.db"


def create_database():

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY NOT NULL,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                skills TEXT NOT NULL,
                location TEXT NOT NULL,
                domain TEXT NOT NULL
            )
        """)

    print("Database and table created successfully.")


def import_jobs():

    df = load_job_dataframe()

    df = df.fillna({
        "location": "Unknown",
        "domain": "Unknown"
    })

    jobs = df.to_dict(orient="records")

    records = []

    for job in jobs:

        records.append((
            job["id"],
            job["title"],
            job["company"],
            "|".join(job["skills"]),
            job["location"],
            job["domain"]
        ))

    with closing(sqlite3.connect(DB_PATH)) as conn, conn:

        conn.executemany("""
            INSERT INTO jobs
            (id, title, company, skills, location, domain)
            VALUES (?, ?, ?, ?, ?, ?)

            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                company = excluded.company,
                skills = excluded.skills,
                location = excluded.location,
                domain = excluded.domain
        """, records)

    print(f"{len(records)} job records imported successfully.")


def load_jobs():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Run python database.py first."
        )

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT * FROM jobs
            ORDER BY rowid
        """)

        rows = cursor.fetchall()

    jobs = []

    for row in rows:

        job = dict(row)

        job["skills"] = job["skills"].split("|")

        jobs.append(job)

    return jobs


if __name__ == "__main__":

    create_database()
    import_jobs()

    print("Database setup completed.")
