"""Summarize recorded benchmark cases, including interrupted runs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def summarize(directory):
    labels = {item["query_id"]: item for item in json.loads(
        Path("data/labeled_queries.json").read_text(encoding="utf-8")
    )}
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("Q??_*.json"))
    ]
    adjudication = directory / "adjudication.json"
    if adjudication.exists():
        judgments = json.loads(adjudication.read_text(encoding="utf-8"))["judgments"]
        for row in rows:
            row.update(judgments.get(f"{row['id']}_{row['mode']}", {}))
    paired_ids = {
        row["id"] for row in rows if row["mode"] == "baseline"
    } & {row["id"] for row in rows if row["mode"] == "agentic"}
    summary = {}
    for mode in ("baseline", "agentic"):
        observed = [row for row in rows if row["mode"] == mode]
        paired = [row for row in observed if row["id"] in paired_ids]
        completed = [row for row in paired if row["status"] == "completed"]
        latencies = sorted(row["latency_seconds"] for row in paired)
        answerable = [row for row in completed if row["is_answerable"]]
        unanswerable = [row for row in completed if not row["is_answerable"]]
        summary[mode] = {
            "recorded": len(observed),
            "paired_completed": len(completed),
            "paired_workflow_completion_rate": len(completed) / len(paired) if paired else None,
            "mean_latency_s": mean(latencies) if latencies else None,
            "p95_latency_s": latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None,
            "answerable_refusal_rate": refusal_rate(answerable),
            "unanswerable_refusal_rate": refusal_rate(unanswerable),
            "mean_retrieval_attempts": average_field(completed, "retrieval_attempts"),
            "answer_correctness": average_field(completed, "answer_correctness"),
            "citation_accuracy": average_field(completed, "citation_accuracy"),
            "answers_adjudicated": sum(row.get("answer_correctness") is not None for row in completed),
            "citations_adjudicated": sum(row.get("citation_accuracy") is not None for row in completed),
            "multi_hop_success_rate": average_field(
                [row for row in completed if row.get("category") == "multi_hop"], "answer_correctness"
            ),
            "mean_recorded_tokens": average_field(completed, "token_count"),
            "document_recall_at_4": mean(context_scores(row, labels[row["id"]])[0] for row in answerable) if answerable else None,
            "document_and_section_precision_at_4": mean(context_scores(row, labels[row["id"]])[1] for row in answerable) if answerable else None,
        }
    return {
        "expected_pairs": len(labels),
        "observed_pairs": len(paired_ids),
        "metrics_on_same_recorded_questions": summary,
        "priority_cases": [
            {
                "id": row["id"],
                "mode": row["mode"],
                "status": row["status"],
                "classification": row.get("state", {}).get("classification"),
                "nodes": row.get("state", {}).get("execution_metrics", {}).get("nodes"),
                "tools": row.get("state", {}).get("selected_tools"),
                "evidence": [{key: item.get(key) for key in ("doc_name", "page_number", "section", "chunk_id")}
                             for item in row.get("evidence", [])],
                "verification": row.get("state", {}).get("verification"),
                "answer": row.get("answer", {}).get("answer"),
                "expected_facts": labels[row["id"]].get("ground_truth_facts"),
                "answer_correctness": row.get("answer_correctness"),
            }
            for row in rows if row["id"] in {"Q08", "Q14", "Q15", "Q16", "Q25"}
        ],
    }


def average_field(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def context_scores(row, label):
    """Benchmark-label overlap proxies over up to four synthesis candidates."""
    if row["mode"] == "agentic":
        context = row.get("state", {}).get("verified_evidence", [])[:4]
    else:
        context = row.get("evidence", [])[:4]
    docs = set(label.get("relevant_docs", []))
    sections = [part.casefold() for part in label.get("relevant_sections", [])]
    recall = len(docs & {chunk.get("doc_name") for chunk in context}) / len(docs) if docs else 0
    count = sum(
        chunk.get("doc_name") in docs and any(
            part in (chunk.get("section", "") + " " + chunk.get("text", "")).casefold() for part in sections
        )
        for chunk in context
    )
    return recall, count / len(context) if context else 0


def refusal_rate(rows):
    return mean(bool(row["answer"]["is_fallback"]) for row in rows) if rows else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2, ensure_ascii=True))
