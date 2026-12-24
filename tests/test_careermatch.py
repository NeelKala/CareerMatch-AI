import pytest

from fastapi.testclient import TestClient

import agent
import agent_api

from api import app


client = TestClient(app)


# -----------------------------------
# Test 1: Check API registration
# -----------------------------------

def test_api_registration():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "/agent/ask" in response.json()["paths"]


# -----------------------------------
# Test 2: Job statistics
# -----------------------------------

def test_job_statistics(monkeypatch):

    sample_jobs = [
        {"domain": "Finance", "location": "Pune"},
        {"domain": "Finance", "location": "Mumbai"},
        {"domain": "Analytics", "location": "Pune"}
    ]

    monkeypatch.setattr(
        agent,
        "load_jobs",
        lambda: sample_jobs
    )

    result = agent.get_job_statistics()

    assert result["total_jobs"] == 3

    assert result["jobs_by_domain"]["Finance"] == 2

    assert result["jobs_by_location"]["Pune"] == 2


# -----------------------------------
# Test 3: Unauthorized tool rejection
# -----------------------------------

def test_invalid_tool():

    with pytest.raises(agent.AgentError):

        agent.execute_tool(
            "delete_database",
            {},
            []
        )


# -----------------------------------
# Test 4: AI agent workflow
# -----------------------------------

def test_agent_workflow(monkeypatch):

    statistics = {
        "total_jobs": 10
    }

    monkeypatch.setattr(
        agent,
        "get_job_statistics",
        lambda: statistics
    )

    def fake_gemini(contents, first_call=False):

        if first_call:

            return {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "name": "get_job_statistics",
                            "args": {}
                        }
                    }
                ]
            }

        tool_response = (
            contents[-1]["parts"][0]
            ["functionResponse"]["response"]
        )

        assert tool_response == statistics

        return {
            "role": "model",
            "parts": [
                {
                    "text": "Our database contains 10 jobs."
                }
            ]
        }

    monkeypatch.setattr(
        agent,
        "call_gemini",
        fake_gemini
    )

    result = agent.run_agent(
        "How many jobs are available?",
        []
    )

    assert result["status"] == "success"

    assert result["steps"] == 2

    assert result["tools_used"][0]["tool"] == (
        "get_job_statistics"
    )


# -----------------------------------
# Test 5: Successful API response
# -----------------------------------

def test_agent_endpoint(monkeypatch):

    def fake_agent(question, skills):

        return {
            "status": "success",
            "answer": "Sample career recommendation",
            "tools_used": [],
            "steps": 1
        }

    monkeypatch.setattr(
        agent_api,
        "run_agent",
        fake_agent
    )

    response = client.post(
        "/agent/ask",
        json={
            "question": "Suggest finance jobs",
            "skills": ["Python", "SQL"]
        }
    )

    assert response.status_code == 200

    assert response.json()["status"] == "success"


# -----------------------------------
# Test 6: Invalid API input
# -----------------------------------

def test_invalid_input():

    response = client.post(
        "/agent/ask",
        json={
            "question": "",
            "skills": ["Python"]
        }
    )

    assert response.status_code == 422


# -----------------------------------
# Test 7: Backend failure handling
# -----------------------------------

def test_agent_failure(monkeypatch):

    def failing_agent(question, skills):

        raise agent.AgentError(
            "Gemini unavailable"
        )

    monkeypatch.setattr(
        agent_api,
        "run_agent",
        failing_agent
    )

    response = client.post(
        "/agent/ask",
        json={
            "question": "Suggest jobs",
            "skills": ["Python"]
        }
    )

    assert response.status_code == 502
    