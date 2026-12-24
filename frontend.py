import re

import streamlit as st
import requests
import pandas as pd

from collections import Counter


# ------------------------------------
# 1. Application configuration
# ------------------------------------

st.set_page_config(
    page_title="CareerMatch AI",
    page_icon="🎯",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"


# ------------------------------------
# 2. API communication
# ------------------------------------

def api_request(method, endpoint, **kwargs):

    try:

        response = requests.request(
            method,
            API_URL + endpoint,
            timeout=480,
            **kwargs
        )

        if not response.ok:

            st.error(
                f"API error: HTTP {response.status_code}"
            )

            try:
                st.json(response.json())
            except ValueError:
                pass

            st.stop()

        return response.json()

    except requests.exceptions.ConnectionError:

        st.error("Cannot connect to the FastAPI backend.")

        st.info(
            "Start the backend using: "
            "python -m uvicorn api:app --reload"
        )

        st.stop()

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")
        st.stop()

    except ValueError:

        st.error("Backend returned invalid JSON.")
        st.stop()


# ------------------------------------
# 3. Helper functions
# ------------------------------------

def normalize_skills(value):

    if isinstance(value, list):

        return [
            skill.strip()
            for skill in value
            if isinstance(skill, str) and skill.strip()
        ]

    if isinstance(value, str):

        return [
            skill.strip()
            for skill in re.split(r"[,;|\n]+", value)
            if skill.strip()
        ]

    return []


def extract_job_list(data):

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in ["jobs", "results", "data", "items"]:

            if isinstance(data.get(key), list):
                return data[key]

    return []


def extract_resume_skills(data):

    if not isinstance(data, dict):
        return []

    for key in [
        "skills",
        "extracted_skills",
        "candidate_skills"
    ]:

        if key in data:
            return normalize_skills(data[key])

    if isinstance(data.get("data"), dict):

        return extract_resume_skills(data["data"])

    return []


def get_api_schema():

    return api_request("GET", "/openapi.json")


# ------------------------------------
# 4. Session state
# ------------------------------------

if "profile_skills" not in st.session_state:

    st.session_state.profile_skills = ""

if "agent_results" not in st.session_state:

    st.session_state.agent_results = {}


# ------------------------------------
# 5. Sidebar navigation
# ------------------------------------

st.sidebar.title("🎯 CareerMatch AI")

st.sidebar.caption(
    "Intelligent career recommendation system"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Resume Analyzer",
        "Job Recommendations",
        "AI Career Assistant"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Your profile")

saved_skills = normalize_skills(
    st.session_state.profile_skills
)

st.sidebar.metric(
    "Identified skills",
    len(saved_skills)
)

for skill in saved_skills:
    st.sidebar.write("• " + skill)

st.sidebar.caption("Python • FastAPI • NLP • RAG")


# ====================================
# PAGE 1: DASHBOARD
# ====================================

if page == "Dashboard":

    st.title("Career Analytics Dashboard")

    st.caption(
        "Explore opportunities and skill requirements "
        "from our job dataset."
    )

    schema = get_api_schema()

    job_routes = [
        path
        for path, methods in schema["paths"].items()
        if "get" in methods
        and "job" in path.lower()
        and "{" not in path
    ]

    if not job_routes:

        st.warning("No GET jobs endpoint was found.")
        st.stop()

    default_index = (
        job_routes.index("/jobs")
        if "/jobs" in job_routes
        else 0
    )

    endpoint = st.selectbox(
        "Job data endpoint",
        job_routes,
        index=default_index
    )

    data = api_request("GET", endpoint)

    jobs = extract_job_list(data)

    if not jobs:

        st.warning("No jobs found.")
        st.json(data)
        st.stop()

    df = pd.DataFrame(jobs)

    total_jobs = len(df)

    total_domains = (
        df["domain"].nunique()
        if "domain" in df.columns else 0
    )

    total_companies = (
        df["company"].nunique()
        if "company" in df.columns else 0
    )

    total_locations = (
        df["location"].nunique()
        if "location" in df.columns else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Jobs", total_jobs)
    col2.metric("Domains", total_domains)
    col3.metric("Companies", total_companies)
    col4.metric("Locations", total_locations)

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Jobs by Domain")

        if "domain" in df.columns:

            domain_counts = df["domain"].value_counts()

            st.bar_chart(domain_counts)

    with right:

        st.subheader("Jobs by Location")

        if "location" in df.columns:

            location_counts = (
                df["location"].value_counts()
            )

            st.bar_chart(location_counts)

    # Most demanded skills

    st.subheader("Most Demanded Skills")

    skill_counter = Counter()

    for job in jobs:

        required_skills = job.get(
            "skills",
            job.get("required_skills", [])
        )

        skills = normalize_skills(required_skills)

        skill_counter.update(
            set(skill.lower() for skill in skills)
        )

    if skill_counter:

        skill_df = pd.DataFrame(
            skill_counter.most_common(10),
            columns=["Skill", "Demand"]
        )

        st.bar_chart(
            skill_df,
            x="Skill",
            y="Demand"
        )

    # Job filtering

    st.subheader("Explore Jobs")

    filtered_df = df.copy()

    if "domain" in df.columns:

        domains = ["All"] + sorted(
            df["domain"].dropna().unique().tolist()
        )

        selected_domain = st.selectbox(
            "Filter by domain",
            domains
        )

        if selected_domain != "All":

            filtered_df = filtered_df[
                filtered_df["domain"] == selected_domain
            ]

    st.dataframe(
        filtered_df,
        use_container_width=True
    )


# ====================================
# PAGE 2: RESUME ANALYZER
# ====================================

elif page == "Resume Analyzer":

    st.title("📄 Resume Analyzer")

    st.write(
        "Upload your PDF resume to identify your skills."
    )

    schema = get_api_schema()

    upload_routes = []

    for path, methods in schema["paths"].items():

        post = methods.get("post", {})

        content = post.get(
            "requestBody", {}
        ).get("content", {})

        if "multipart/form-data" in content:

            upload_routes.append(path)

    if not upload_routes:

        st.warning(
            "No resume upload endpoint found."
        )

        st.stop()

    endpoint = st.selectbox(
        "Select your resume extraction endpoint",
        upload_routes
    )

    # Detect actual file parameter in FastAPI

    body_schema = (
        schema["paths"][endpoint]["post"]
        ["requestBody"]["content"]
        ["multipart/form-data"]["schema"]
    )

    if "$ref" in body_schema:

        schema_name = body_schema["$ref"].split("/")[-1]

        body_schema = (
            schema["components"]["schemas"][schema_name]
        )

    file_field = "file"

    for name, properties in body_schema.get(
        "properties", {}
    ).items():

        if properties.get("format") == "binary":

            file_field = name
            break

    uploaded_file = st.file_uploader(
        "Upload PDF resume",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.write(
            "Selected file:",
            uploaded_file.name
        )

        if uploaded_file.size > 5 * 1024 * 1024:

            st.error("Please upload a PDF under 5 MB.")
            st.stop()

        if st.button("Analyze Resume", type="primary"):

            files = {
                file_field: (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf"
                )
            }

            with st.spinner("Analyzing your resume..."):

                result = api_request(
                    "POST",
                    endpoint,
                    files=files
                )

            skills = extract_resume_skills(result)

            if skills:

                st.session_state.profile_skills = (
                    ", ".join(skills)
                )

                st.success("Resume analyzed successfully!")

                st.metric("Skills Detected", len(skills))

                st.subheader("Extracted Skills")

                for skill in skills:

                    st.success(skill)

                st.info(
                    "Go to Job Recommendations "
                    "to find matching opportunities."
                )

            else:

                st.warning(
                    "No skills identified in the response."
                )

            with st.expander("View backend response"):

                st.json(result)


# ====================================
# PAGES 3 AND 4: AI FEATURES
# ====================================

elif page in [
    "Job Recommendations",
    "AI Career Assistant"
]:

    if page == "Job Recommendations":

        st.title("🚀 Find Matching Jobs")

        default_question = (
            "Recommend the three best jobs from our "
            "database based on my skills. Explain "
            "matching skills and missing skills."
        )

    else:

        st.title("🤖 AI Career Assistant")

        default_question = ""

    st.caption(
        "Powered by Gemini, RAG and AI function calling."
    )

    with st.form("career_form"):

        skills_text = st.text_area(
            "Your skills (comma-separated)",
            value=st.session_state.profile_skills
        )

        question = st.text_area(
            "What would you like to know?",
            value=default_question,
            max_chars=2000
        )

        consent = st.checkbox(
            "I agree to send my question and skills "
            "to Gemini."
        )

        submitted = st.form_submit_button(
            "Get AI Response",
            type="primary"
        )

    if submitted:

        if not question.strip():

            st.warning("Please enter a question.")

        elif not consent:

            st.warning(
                "Please confirm before using Gemini."
            )

        else:

            skills = normalize_skills(skills_text)

            st.session_state.profile_skills = (
                ", ".join(skills)
            )

            payload = {
                "question": question,
                "skills": skills[:50]
            }

            st.session_state.agent_results.pop(
                page, None
            )

            with st.spinner("AI is analyzing your request..."):

                result = api_request(
                    "POST",
                    "/agent/ask",
                    json=payload
                )

            st.session_state.agent_results[page] = result

    result = st.session_state.agent_results.get(page)

    if result:

        if result.get("status") == "success":

            st.subheader("AI Recommendations")

            st.write(result.get("answer", ""))

        else:

            st.warning(
                "The agent could not complete the request."
            )

        # Display jobs retrieved by the AI agent

        tools_used = result.get("tools_used", [])

        displayed_ids = set()

        for tool in tools_used:

            tool_result = tool.get("result", {})

            if not isinstance(tool_result, dict):
                continue

            sources = tool_result.get("sources", [])

            for job in sources:

                job_id = str(job.get("job_id", ""))

                if job_id and job_id in displayed_ids:
                    continue

                if job_id:
                    displayed_ids.add(job_id)

                with st.container(border=True):

                    st.subheader(
                        job.get("title", "Job")
                    )

                    st.write(
                        job.get("company", ""),
                        "•",
                        job.get("location", "")
                    )

                    score = job.get("skill_score")

                    if isinstance(score, (int, float)):

                        st.metric("Skill Match", f"{score}%")

                        st.progress(
                            min(100, max(0, int(score)))
                        )

                    st.write("**Matching skills**")

                    st.write(
                        ", ".join(
                            job.get("matching_skills", [])
                        ) or "None"
                    )

                    st.write("**Skills to learn**")

                    st.write(
                        ", ".join(
                            job.get("missing_skills", [])
                        ) or "None"
                    )

        with st.expander("View AI agent tool calls"):

            st.json(tools_used)

        st.caption(
            f"Agent steps: {result.get('steps', 0)}"
        )

st.divider()

st.caption(
    "CareerMatch AI | Built by Neel Kala"
)