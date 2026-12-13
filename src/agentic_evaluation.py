"""Run comparable agentic workflow evaluations and write measured JSON/CSV output.

This script intentionally records only results from a real workflow invocation;
it never inserts expected answers into responses or fabricates improvement claims.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from src.agentic import get_agentic_workflow


def run_agentic_evaluation(input_path: str = "data/labeled_queries.json", output_prefix: str = "data/agentic_evaluation_results") -> dict:
    with open(input_path, encoding="utf-8") as handle:
        questions = json.load(handle)
    workflow = get_agentic_workflow()
    rows = []
    for item in questions:
        started = time.perf_counter()
        result = workflow.run(item["query"])
        state = result if result["status"] == "completed" else workflow.resume(result["workflow_id"], {"decision": "approve", "comment": "Evaluation reviewer approval"})
        answer = state.get("final_response", {})
        rows.append({
            "query_id": item.get("query_id"), "category": item.get("category"), "workflow_status": state["status"],
            "is_answerable": item.get("is_answerable"), "is_fallback": answer.get("is_fallback", True),
            "citation_count": len(answer.get("citations", [])), "retrieval_attempts": state.get("retry_count", 0) + 1,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "tool_count": len(state.get("selected_tools", [])),
        })
    answerable = [r for r in rows if r["is_answerable"]]
    unanswerable = [r for r in rows if not r["is_answerable"]]
    report = {"run_metadata": {"input": input_path, "queries": len(rows)}, "summary": {
        "task_completion_rate": sum(r["workflow_status"] == "completed" for r in rows) / len(rows) if rows else 0,
        "citation_presence_rate": sum(r["citation_count"] > 0 for r in answerable) / len(answerable) if answerable else 0,
        "out_of_scope_refusal_rate": sum(r["is_fallback"] for r in unanswerable) / len(unanswerable) if unanswerable else 0,
        "average_retrieval_attempts": sum(r["retrieval_attempts"] for r in rows) / len(rows) if rows else 0,
        "average_latency_ms": sum(r["latency_ms"] for r in rows) / len(rows) if rows else 0,
    }, "detailed_results": rows}
    json_path = Path(f"{output_prefix}.json")
    csv_path = Path(f"{output_prefix}.csv")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["query_id"])
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    run_agentic_evaluation()
