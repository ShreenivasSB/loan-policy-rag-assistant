import pytest

from src.agent_tools import RegulatoryTools
from src.agentic import AgenticWorkflow


class EmptyTools(RegulatoryTools):
    def __init__(self):
        self.calls = 0

    def search_regulatory_documents(self, payload):
        self.calls += 1
        return {"tool_name": "search_regulatory_documents", "data": []}


def test_review_survives_restart_and_rejects(tmp_path):
    path = str(tmp_path / "workflow.sqlite")
    workflow = AgenticWorkflow(EmptyTools(), path)
    result = workflow.run("Which rule?")
    assert result["status"] == "awaiting_human_review"
    workflow.close()
    resumed = AgenticWorkflow(EmptyTools(), path)
    try:
        result = resumed.resume(result["workflow_id"], {"decision": "reject"})
        assert result["final_response"]["is_fallback"]
        assert result["human_review_status"] == "reject"
        with pytest.raises(ValueError):
            resumed.resume(result["workflow_id"], {"decision": "approve"})
    finally:
        resumed.close()


def test_retry_exhaustion_and_duplicate_id(tmp_path):
    workflow = AgenticWorkflow(EmptyTools(), str(tmp_path / "workflow.sqlite"))
    try:
        result = workflow.run("What are the penal charge disclosure requirements?", "retry-test")
        assert result["retry_count"] == 2
        assert result["execution_metrics"]["nodes"].count("research") == 3
        assert result["final_response"]["is_fallback"]
        with pytest.raises(ValueError):
            workflow.run("Which rule?", "retry-test")
    finally:
        workflow.close()


def test_out_of_scope_skips_search(tmp_path):
    tools = EmptyTools()
    workflow = AgenticWorkflow(tools, str(tmp_path / "workflow.sqlite"))
    try:
        result = workflow.run("What is the weather today?")
        assert result["final_response"]["is_fallback"]
        assert tools.calls == 0
    finally:
        workflow.close()
