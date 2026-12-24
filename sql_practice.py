
import sqlite3
from contextlib import closing
from uuid import uuid4
from database import DB_PATH

with closing(sqlite3.connect(DB_PATH)) as conn:

    cursor = conn.cursor()

    # 1. Display all jobs
    print("\n1. All Available Jobs")

    cursor.execute("SELECT * FROM jobs")

    for row in cursor.fetchall():
        print(row)

    # 2. Filter jobs by location
    print("\n2. Jobs in Pune")

    cursor.execute("""
        SELECT title, company
        FROM jobs
        WHERE location = ?
    """, ("Pune",))

    for row in cursor.fetchall():
        print(row)

    # 3. Count total jobs
    print("\n3. Total Available Jobs")

    cursor.execute("SELECT COUNT(*) FROM jobs")

    print(cursor.fetchone()[0])

    # 4. Group jobs by domain
    print("\n4. Jobs by Domain")

    cursor.execute("""
        SELECT domain, COUNT(*) AS total_jobs
        FROM jobs
        GROUP BY domain
        ORDER BY total_jobs DESC, domain
    """)

    for row in cursor.fetchall():
        print(row)

    # 5. Group jobs by location
    print("\n5. Jobs by Location")

    cursor.execute("""
        SELECT location, COUNT(*) AS total_jobs
        FROM jobs
        GROUP BY location
        ORDER BY total_jobs DESC, location
    """)

    for row in cursor.fetchall():
        print(row)

    # 6. Search job titles
    print("\n6. Search Analyst Jobs")

    cursor.execute("""
        SELECT title, company
        FROM jobs
        WHERE title LIKE ?
    """, ("%Analyst%",))

    for row in cursor.fetchall():
        print(row)

    # 7. Practice CRUD operations safely
    print("\n7. CRUD Demonstration")

    demo_id = uuid4().hex

    conn.execute("BEGIN")

    try:

        # CREATE
        cursor.execute("""
            INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?)
        """, (
            demo_id,
            "Finance Intern",
            "Demo Company",
            "Excel|Finance",
            "Mumbai",
            "Finance"
        ))

        print("New job inserted.")

        # READ
        cursor.execute("""
            SELECT * FROM jobs WHERE id = ?
        """, (demo_id,))

        print("Inserted Job:", cursor.fetchone())

        # UPDATE
        cursor.execute("""
            UPDATE jobs
            SET location = ?
            WHERE id = ?
        """, ("Pune", demo_id))

        print("Job location updated.")

        cursor.execute("""
            SELECT * FROM jobs WHERE id = ?
        """, (demo_id,))

        print("Updated Job:", cursor.fetchone())

        # DELETE
        cursor.execute("""
            DELETE FROM jobs WHERE id = ?
        """, (demo_id,))

        print("Demo job deleted.")

    finally:

        conn.rollback()

        print("Practice transaction rolled back.")
