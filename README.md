# CareerMatch AI

An AI-powered career recommendation and skill-gap analysis application that helps students and early-career professionals identify suitable roles, understand missing skills, and explore career opportunities using a structured job dataset.

Built with **Python, FastAPI, SQLite, NLP, Pandas, Streamlit, and Google Gemini**.

## Application Screenshots

### 1. Career Analytics Dashboard
![Dashboard](screenshots/dashboard.png)

### 2. Resume Analyzer
![Resume Analyzer](screenshots/resume_analyzer.png)

### 3. Job Recommendations
![Job Recommendations](screenshots/job_recommendations.png)

### 4. AI Career Assistant
![AI Assistant](screenshots/ai_assistant.png)

## Features

- **Resume analysis:** Extract text and identify relevant skills from uploaded PDF resumes.
- **Job recommendations:** Compare candidate skills and text with job requirements to identify matching roles.
- **Skill-gap analysis:** Show matching skills, missing skills, and a skill-match percentage.
- **NLP and retrieval:** Use TF-IDF and cosine similarity for lexical retrieval, with optional semantic and vector retrieval support where the embedding backend is available.
- **Retrieval-Augmented Generation (RAG):** Retrieve relevant job records before generating career advice.
- **AI career assistant:** Use Gemini function calling to select read-only job search and statistics tools.
- **Interactive dashboard:** Visualize job distributions by domain and location, in-demand skills, and job records.
- **REST API:** Access backend functionality through FastAPI and interactive Swagger documentation.

## Technology stack

| Component | Technologies |
| --- | --- |
| Programming language | Python 3.13 |
| Data processing and analytics | Pandas, CSV |
| Database | SQLite |
| Backend | FastAPI, Pydantic, Uvicorn |
| Resume processing | PDF parsing, regular expressions, text preprocessing |
| Recommendation and retrieval | Skill matching, TF-IDF, cosine similarity, optional embeddings |
| Generative AI | Google Gemini REST API, RAG, function calling |
| Frontend | Streamlit, Requests |
| Configuration | Environment variables, python-dotenv |
| Testing | Pytest, HTTPX |
| Version control | Git, GitHub |

## System architecture

```mermaid
flowchart TD
    U[Candidate] --> UI[Streamlit frontend]
    UI -->|HTTP requests and JSON| API[FastAPI backend]
    API --> R[Resume parser and skill extraction]
    API --> M[Recommendation engine]
    API --> A[AI agent]
    M --> D[(SQLite job database)]
    A -->|Select tools| T[Job search and analytics]
    T --> D
    T --> Q[RAG retrieval]
    A <-->|Function calls and results| G[Google Gemini]
    Q --> D
```

The frontend handles user interaction, while the backend manages data access, text processing, matching, retrieval, and AI logic. Gemini requests tools by name; the Python backend validates and executes only allowlisted functions.

## Getting started

### Prerequisites

- Python 3.13; use a compatible version if an optional embedding package requires it
- Git
- A Gemini API key and a compatible Gemini model for the AI features

### 1. Clone the repository

```bash
git clone https://github.com/NeelKala/CareerMatch-AI.git
cd CareerMatch-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to a new `.env` file in the project root and enter your own credentials:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=your_supported_model_name
```

Keep `.env` private. Never commit real API keys, personal resumes, or sensitive database records.

### 5. Prepare the job database

The application uses a SQLite database populated from the project's sample job dataset. Keep the non-sensitive CSV dataset and database initialization code in the repository, and run the project's initialization/import routine before using the dashboard.

Verify that the job database contains records:

```bash
python -c "from database import load_jobs; print('Jobs loaded:', len(load_jobs()))"
```

If this reports zero records or a missing database/table, initialize the database from the sample CSV first.

### 6. Run the backend

In the first terminal:

```bash
python -m uvicorn api:app --reload
```

- Backend: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- OpenAPI specification: http://127.0.0.1:8000/openapi.json

### 7. Run the frontend

In a second terminal, activate the same virtual environment and run:

```bash
python -m streamlit run frontend.py
```

Open http://localhost:8501 in your browser. Keep both servers running.

## Application walkthrough

1. Open the dashboard to explore the available job dataset and skill-demand charts.
2. Upload a sample PDF resume in the Resume Analyzer and review the extracted skills.
3. Open Job Recommendations to identify relevant jobs and compare skill gaps.
4. Ask the AI Career Assistant a question about suitable roles or skills to develop.
5. Inspect the agent's retrieved job sources and tool calls to understand how the response was produced.

## API example

**POST** `/agent/ask`

```json
{
  "question": "Recommend finance internships matching my skills.",
  "skills": ["Python", "SQL", "Excel"]
}
```

The agent can retrieve job records or calculate dataset statistics, then generate career guidance based on those results. A successful response includes an answer, tool-call history, and the number of agent steps. Exact recommendations depend on the database and model response.

## Testing

Run the automated test suite:

```bash
python -m pytest tests -v
```

The tests cover API registration, job statistics, unauthorized tool rejection, the agent workflow, successful API responses, input validation, and upstream error handling. Mocked Gemini calls make these tests independent of the live API; manually test the resume upload and live model integration separately.

## Project structure

Selected core files:

```text
CareerMatch-AI/
├── api.py                 # FastAPI application and routes
├── database.py            # SQLite data access
├── data_loader.py         # Job dataset loading
├── matcher.py             # Skill-based recommendation logic
├── resume_parser.py       # PDF text and skill extraction
├── rag.py                 # Retrieval and grounded generation
├── rag_api.py             # RAG API routes
├── agent.py               # Gemini function-calling workflow
├── agent_api.py           # Agent API routes
├── frontend.py            # Streamlit interface
├── tests/
│   └── test_careermatch.py # Automated tests
├── .env.example           # Configuration template
├── .gitignore             # Excluded secrets and local files
├── requirements.txt       # Python dependencies
└── README.md
```

## Design considerations and limitations

- Job records come from a sample dataset and are not verified live vacancies.
- Skill-match scores measure overlap with job requirements, not a candidate's probability of being hired.
- Text extraction works best with text-based PDFs; scanned documents may require OCR.
- Embedding and vector retrieval features depend on compatible optional libraries; lexical retrieval is available as a fallback.
- Gemini features require network access, a valid API key, a supported model, and available quota.
- AI-generated advice may contain inaccuracies and should be evaluated against the retrieved sources.
- The project is designed as a local portfolio application; authentication, rate limiting, deployment configuration, and persistent storage should be reviewed before public hosting.

## Future improvements

- Integrate verified job listing sources.
- Evaluate and improve semantic ranking quality.
- Add personalized learning roadmaps and interview preparation.
- Introduce user authentication and saved profiles.
- Deploy the frontend and backend with secure configuration and monitoring.

## Author

**Neel Kala** — Computer Science Engineering student interested in AI, data analytics, and financial analytics.

[GitHub profile](https://github.com/NeelKala)
