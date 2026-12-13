import pytest

from src.agentic import AgenticWorkflow
from src.agent_tools import RegulatoryTools
from src.evidence_verification import EvidenceJudgment


class Tools(RegulatoryTools):
    def __init__(self):
        self._chunks = [{"chunk_id": 1, "doc_name": "a.pdf", "page_number": 1,
                         "effective_date": "2020-01-01", "status": "current", "text": "Loan terms"}]

    def search_regulatory_documents(self, payload):
        return {"tool_name": "search_regulatory_documents", "data": self._chunks}


class ConflictVerifier:
    def evidence(self, query, chunks):
        return EvidenceJudgment(relevant_ids=[1], sufficient=True, contradictions=["Conflicting requirements"], missing_information=[])


class FailingVerifier:
    def evidence(self, query, chunks):
        raise ValueError("Malformed output")


@pytest.mark.parametrize("verifier", [ConflictVerifier(), FailingVerifier()])
def test_conflict_and_malformed_verification_refuse(tmp_path, verifier):
    workflow = AgenticWorkflow(Tools(), str(tmp_path / "state.sqlite"), verifier)
    try:
        result = workflow.run("What are the loan terms?")
        assert result["final_response"]["is_fallback"]
        assert result["retry_count"] == 2
        assert result["verification"]["issues"]
    finally:
        workflow.close()


@pytest.mark.parametrize("decision", ["approve", "research_more"])
def test_review_routes_to_research(tmp_path, decision):
    workflow = AgenticWorkflow(Tools(), str(tmp_path / "state.sqlite"), ConflictVerifier())
    try:
        pending = workflow.run("Which rule?")
        result = workflow.resume(pending["workflow_id"], {"decision": decision})
        assert "research" in result["execution_metrics"]["nodes"]
        assert result["human_review_status"] == decision
    finally:
        workflow.close()


def test_sessions_have_distinct_queries(tmp_path):
    workflow = AgenticWorkflow(Tools(), str(tmp_path / "state.sqlite"), ConflictVerifier())
    try:
        first = workflow.run("Which rule?")
        second = workflow.run("Which rule applies?")
        assert first["workflow_id"] != second["workflow_id"]
        assert workflow.status(first["workflow_id"])["state"]["original_query"] == "Which rule?"
    finally:
        workflow.close()
