"""Measured paired benchmark. Historical result files are never overwritten."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from src.agentic import AgenticWorkflow
from src.agent_tools import RegulatoryTools
from src.generation import LLM_MODEL, generate_grounded_answer


def load_saved_case(path, item, mode):
    if not path.exists():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Unreadable benchmark artifact: {path}") from exc
    if (row.get("id"), row.get("mode"), row.get("query")) != (item["query_id"], mode, item["query"]):
        raise ValueError(f"Benchmark artifact does not match the requested case: {path}")
    return row


def run(query_ids=None, resume_dir=None):
    questions = json.loads(Path("data/labeled_queries.json").read_text(encoding="utf-8"))
    if query_ids:
        known = {item["query_id"] for item in questions}
        unknown = set(query_ids) - known
        if unknown:
            raise ValueError(f"Unknown benchmark IDs: {', '.join(sorted(unknown))}")
        indexed = {item["query_id"]: item for item in questions}
        questions = [indexed[query_id] for query_id in dict.fromkeys(query_ids)]
    directory = resume_dir or (Path("data/evaluations") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if resume_dir is not None:
        if query_ids:
            raise ValueError("Resume processes the full benchmark. Omit --query-ids.")
        if not directory.is_dir():
            raise ValueError(f"Benchmark run directory does not exist: {directory}")
    else:
        directory.mkdir(parents=True)
    tools = None
    workflow = None
    rows = []
    for item in questions:
        for mode in ("baseline", "agentic"):
            artifact = directory / f"{item['query_id']}_{mode}.json"
            saved = load_saved_case(artifact, item, mode)
            if saved is not None and saved.get("status") in {"completed", "awaiting_human_review"}:
                rows.append(saved)
                print(item["query_id"], mode, "reused", flush=True)
                continue
            if tools is None:
                tools = RegulatoryTools()
            started = time.perf_counter()
            row = {"id": item["query_id"], "mode": mode, "query": item["query"],
                   "category": item["category"], "is_answerable": item["is_answerable"]}
            try:
                if mode == "baseline":
                    candidates = tools.retriever.search(item["query"], top_k=10)
                    evidence = tools.reranker.rerank(item["query"], candidates, top_k=4)
                    answer = generate_grounded_answer(item["query"], evidence, top_k=4, model=LLM_MODEL)
                    row.update(answer=answer, evidence=evidence, status="completed", retrieval_attempts=1)
                else:
                    if workflow is None:
                        workflow = AgenticWorkflow(tools, str(directory / "checkpoints.sqlite"))
                    state = workflow.run(item["query"])
                    row.update(state=state, answer=state.get("final_response", {}),
                               evidence=state.get("retrieved_evidence", []), status=state["status"],
                               retrieval_attempts=state.get("execution_metrics", {}).get("nodes", []).count("research"))
            except Exception as exc:
                row.update(status="error", error=type(exc).__name__)
            row["latency_seconds"] = time.perf_counter() - started
            row["answer_correctness"] = None
            row["citation_accuracy"] = None
            rows.append(row)
            temporary = artifact.with_suffix(".tmp")
            temporary.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(artifact)
            print(item["query_id"], mode, row["status"], round(row["latency_seconds"], 1), flush=True)
    metadata = {"model": LLM_MODEL, "corpus_sha256": hashlib.sha256(Path("data/chunks.json").read_bytes()).hexdigest(),
                "note": "Correctness and citation accuracy require adjudication. Pending human reviews remain pending.", "rows": rows}
    (directory / "results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["id", "mode", "status", "latency_seconds", "retrieval_attempts", "answer_correctness", "citation_accuracy"]
    with (directory / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if workflow is not None:
        workflow.close()
    print(directory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-ids", nargs="+", help="Optional subset in execution order, such as Q08 Q14 Q15 Q16 Q25.")
    parser.add_argument("--resume-dir", type=Path, help="Resume a stopped run. Do not use while another writer is active.")
    args = parser.parse_args()
    run(args.query_ids, args.resume_dir)
