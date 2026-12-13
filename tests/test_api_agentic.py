from fastapi.testclient import TestClient
import pytest

import api
from src.agentic import AgenticWorkflow
from tests.test_workflow_execution import EmptyTools


@pytest.fixture
def client(tmp_path, monkeypatch):
    workflow = AgenticWorkflow(EmptyTools(), str(tmp_path / "api.sqlite"))
    monkeypatch.setattr(api, "get_agentic_workflow", lambda: workflow)
    monkeypatch.setenv("REVIEWER_TOKEN", "test-review-secret")
    yield TestClient(api.app)
    workflow.close()


def test_review_authorization(client):
    pending = client.post("/agentic/query", json={"query": "Which rule?"}).json()
    url = f"/agentic/workflows/{pending['workflow_id']}/review"
    assert client.post(url, json={"decision": "reject"}).status_code == 403
    assert client.post(url, json={"decision": "reject"}, headers={"X-Reviewer-Token": "wrong"}).status_code == 403
    result = client.post(url, json={"decision": "reject"}, headers={"X-Reviewer-Token": "test-review-secret"})
    assert result.status_code == 200
    assert result.json()["final_response"]["is_fallback"]


def test_missing_workflow(client):
    assert client.get("/agentic/workflows/unknown").status_code == 404


def test_unicode_reviewer_token_mismatch_is_rejected(client, monkeypatch):
    monkeypatch.setenv("REVIEWER_TOKEN", "téšt-secret")
    result = client.post("/agentic/workflows/unused/review", json={"decision": "approve"},
                         headers={"X-Reviewer-Token": "wrong"})
    assert result.status_code == 403


def test_baseline_input_validation(client):
    assert client.post("/query", json={"query": "x"}).status_code == 422
    assert client.post("/agentic/query", json={"query": "x"}).status_code == 422


def test_openapi_retains_baseline(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert all(path in paths for path in ["/query", "/health", "/documents", "/agentic/query"])


def test_review_after_api_checkpoint_reopen(tmp_path, monkeypatch):
    path = str(tmp_path / "restarted-api.sqlite")
    first = AgenticWorkflow(EmptyTools(), path)
    monkeypatch.setattr(api, "get_agentic_workflow", lambda: first)
    monkeypatch.setenv("REVIEWER_TOKEN", "only-authorized")
    client = TestClient(api.app)
    try:
        first_id = client.post("/agentic/query", json={"query": "Which rule?"}).json()["workflow_id"]
        second_id = client.post("/agentic/query", json={"query": "Which rule applies?"}).json()["workflow_id"]
    finally:
        first.close()
    restarted = AgenticWorkflow(EmptyTools(), path)
    monkeypatch.setattr(api, "get_agentic_workflow", lambda: restarted)
    try:
        first_url = f"/agentic/workflows/{first_id}"
        second_url = f"/agentic/workflows/{second_id}"
        assert client.get(first_url).json()["state"]["original_query"] == "Which rule?"
        status = client.post(f"{first_url}/review", json={"decision": "reject"},
                             headers={"X-Reviewer-Token": "only-authorized"})
        assert status.status_code == 200
        assert client.get(first_url).json()["status"] == "completed"
        assert client.get(second_url).json()["status"] == "awaiting_human_review"
        assert client.get(second_url).json()["state"]["original_query"] == "Which rule applies?"
    finally:
        restarted.close()


def test_baseline_response_contract(client, monkeypatch):
    class Retriever:
        def search(self, query, top_k):
            return [{"doc_name": "a.pdf", "page_number": 1, "text": "Clause"}]
    class Reranker:
        def rerank(self, query, candidates, top_k):
            return candidates
    monkeypatch.setattr(api, "get_retriever", lambda: Retriever())
    monkeypatch.setattr(api, "get_reranker", lambda: Reranker())
    monkeypatch.setattr(api, "generate_grounded_answer", lambda **kwargs: {
        "query": kwargs["query"], "detected_language": "english", "translated_query": kwargs["query"],
        "answer": "Grounded answer", "english_answer": "Grounded answer", "is_fallback": False,
        "citations": [{"doc_name": "a.pdf", "page_number": 1, "section": "Clause", "status": "current", "is_superseded": False, "citation_label": "[a.pdf, Page 1]"}],
        "staleness_notices": []})
    result = client.post("/query", json={"query": "What are the loan terms?"})
    assert result.status_code == 200
    assert result.json()["retrieval_count"] == 1
    assert result.json()["citations"][0]["doc_name"] == "a.pdf"
