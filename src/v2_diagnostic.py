"""Compare V2 on a small subset, reusing saved V1 and baseline results."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from src.agentic_v2 import AgenticWorkflowV2, corpus_tools
from src.generation import LLM_MODEL, generate_grounded_answer

V1 = Path("data/evaluations/20261208T135350Z")
EXPANDED = Path("data/expanded_v2")
MODES = ("agentic_v2_original", "agentic_v2_expanded", "baseline_expanded")


def persist(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def run(ids, modes=MODES):
    labels = {q["query_id"]: q for q in json.loads(
        Path("data/labeled_queries.json").read_text(encoding="utf-8"))}
    original = json.loads((V1 / "results.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(Path("data/chunks.json").read_bytes()).hexdigest()
    if len(original["rows"]) != 72 or original["model"] != LLM_MODEL or original["corpus_sha256"] != digest:
        raise ValueError("Completed v1 model or corpus differs from the diagnostic inputs")
    historical = {(r["id"], r["mode"]): r for r in original["rows"]}
    out = Path("data/evaluations") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-v2-diagnostic")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    base_tools = corpus_tools()
    expanded_tools = corpus_tools(EXPANDED)
    runners = {
        "agentic_v2_original": AgenticWorkflowV2(base_tools, str(out / "original.sqlite")),
        "agentic_v2_expanded": AgenticWorkflowV2(expanded_tools, str(out / "expanded.sqlite")),
    }
    rows = []
    try:
        for ident in ids:
            item = labels[ident]
            for saved_mode, mode in (("baseline", "baseline_original"), ("agentic", "agentic_v1_original")):
                old = historical[ident, saved_mode] | {"mode": mode, "reused": True}
                persist(out / f"{ident}_{mode}.json", old)
                rows.append(old)
            for mode in modes:
                query = item["query"]
                started = time.perf_counter()
                row = {"id": ident, "mode": mode, "query": query,
                       "category": item["category"], "is_answerable": item["is_answerable"]}
                try:
                    if mode in runners:
                        workflow = runners[mode]
                        state = workflow.run(query)
                        status = state["status"]
                        if status == "awaiting_human_review":
                            state = workflow.status(state["workflow_id"])["state"]
                        metrics = state.get("execution_metrics", {})
                        row.update(status=status, state=state, answer=state.get("final_response", {}),
                                   retrieval_attempts=metrics.get("nodes", []).count("research"),
                                   token_count=metrics.get("model_tokens"))
                    else:
                        evidence = expanded_tools.reranker.rerank(
                            query, expanded_tools.retriever.search(query, top_k=10), top_k=4
                        )
                        answer = generate_grounded_answer(query, evidence, top_k=4, model=LLM_MODEL)
                        row.update(status="completed", answer=answer, evidence=evidence, retrieval_attempts=1,
                                   token_count=answer.get("generation_tokens"))
                except Exception as exc:
                    row.update(status="error", error=type(exc).__name__)
                row["latency_seconds"] = time.perf_counter() - started
                rows.append(row)
                persist(out / f"{ident}_{mode}.json", row)
                print(ident, mode, row["status"], round(row["latency_seconds"], 2), flush=True)
        persist(out / "results.json", {"model": LLM_MODEL, "original_corpus_sha256": digest,
                                        "workflow_source_sha256": hashlib.sha256(
                                            Path("src/agentic_v2.py").read_bytes()).hexdigest(),
                                        "expanded_corpus_sha256": hashlib.sha256(
                                            (EXPANDED / "chunks.json").read_bytes()).hexdigest(),
                                        "rows": rows})
    finally:
        for workflow in runners.values():
            workflow.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-ids", nargs="+", default=["Q08", "Q14", "Q16", "Q29"])
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    args = parser.parse_args()
    run(list(dict.fromkeys(args.query_ids)), tuple(dict.fromkeys(args.modes)))
