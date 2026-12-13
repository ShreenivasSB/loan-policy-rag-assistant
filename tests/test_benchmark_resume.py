import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from src import compare_evaluation


def test_resume_reuses_all_completed_artifacts(tmp_path, monkeypatch):
    questions = json.loads(Path("data/labeled_queries.json").read_text(encoding="utf-8"))
    for item in questions:
        for mode in ("baseline", "agentic"):
            path = tmp_path / f"{item['query_id']}_{mode}.json"
            path.write_text(json.dumps({"id": item["query_id"], "mode": mode,
                                        "query": item["query"], "status": "completed"}), encoding="utf-8")
    constructor = Mock(side_effect=AssertionError("Completed cases should make no model calls"))
    monkeypatch.setattr(compare_evaluation, "RegulatoryTools", constructor)
    compare_evaluation.run(resume_dir=tmp_path)
    constructor.assert_not_called()
    assert len(json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))["rows"]) == 72


def test_resume_rejects_mismatched_case(tmp_path):
    path = tmp_path / "Q01_baseline.json"
    path.write_text('{"id":"Q01","mode":"baseline","query":"Old question"}', encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        compare_evaluation.load_saved_case(path, {"query_id": "Q01", "query": "New question"}, "baseline")


def test_resume_runs_only_missing_mode(tmp_path, monkeypatch):
    questions = json.loads(Path("data/labeled_queries.json").read_text(encoding="utf-8"))
    missing = questions[-1]["query_id"]
    for item in questions:
        for mode in ("baseline", "agentic"):
            if mode == "baseline" and item["query_id"] == missing:
                continue
            path = tmp_path / f"{item['query_id']}_{mode}.json"
            path.write_text(json.dumps({"id": item["query_id"], "mode": mode,
                                        "query": item["query"], "status": "completed"}), encoding="utf-8")
    tools = Mock()
    tools.retriever.search.return_value = []
    tools.reranker.rerank.return_value = []
    generate = Mock(return_value={"answer": "Unavailable", "is_fallback": True})
    monkeypatch.setattr(compare_evaluation, "RegulatoryTools", lambda: tools)
    monkeypatch.setattr(compare_evaluation, "generate_grounded_answer", generate)
    monkeypatch.setattr(compare_evaluation, "AgenticWorkflow", Mock(side_effect=AssertionError("All agentic cases are saved")))
    compare_evaluation.run(resume_dir=tmp_path)
    tools.retriever.search.assert_called_once_with(questions[-1]["query"], top_k=10)
    generate.assert_called_once()
    assert json.loads((tmp_path / f"{missing}_baseline.json").read_text(encoding="utf-8"))["status"] == "completed"
