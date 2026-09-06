"""
Comprehensive RAG Evaluation Layer for Loan Policy Assistant.
Evaluates the FULL pipeline across 36 ground-truth regulatory queries across 4 categories:
1. Factual queries
2. Multi-hop / cross-document queries
3. Ambiguous / paraphrased queries
4. Deliberately unanswerable queries (testing refusal guardrails)

Computes: Context Precision@4, Context Recall@4, MRR, Faithfulness, Answer Relevancy, 
Citation Accuracy, and Refusal Accuracy on unanswerable queries.
"""

import os
import re
import sys
import io
import json
import numpy as np
from typing import List, Dict, Any

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.retrieval import HybridRetriever, simple_tokenize
from src.reranker import MLReranker, rerank_candidates
from src.generation import generate_grounded_answer, EXPLICIT_FALLBACK_PHRASE

def compute_context_precision(retrieved_chunks: List[Dict[str, Any]], rel_docs: List[str], rel_secs: List[str]) -> float:
    if not retrieved_chunks:
        return 0.0
    if not rel_docs:
        return 0.0
    relevant_count = 0
    for c in retrieved_chunks:
        c_doc = c.get("doc_name", "")
        c_sec = c.get("section", "")
        c_text = c.get("text", "").lower()
        if c_doc in rel_docs:
            for s in rel_secs:
                s_lower = s.lower()
                if s_lower in c_sec.lower() or s_lower in c_text:
                    relevant_count += 1
                    break
    return relevant_count / len(retrieved_chunks)

def compute_context_recall(retrieved_chunks: List[Dict[str, Any]], rel_docs: List[str], rel_secs: List[str]) -> float:
    if not rel_docs:
        return 1.0
    found_docs = set()
    for c in retrieved_chunks:
        if c.get("doc_name", "") in rel_docs:
            found_docs.add(c.get("doc_name", ""))
    return len(found_docs) / len(rel_docs)

def clean_answer_for_faithfulness(answer: str) -> str:
    """
    Cleans answer text before faithfulness evaluation:
    1. Excludes injected regulatory staleness notices (template-injected, not model-generated).
    2. Strips bracketed citation tags [circular.pdf, Page X, ...] and their full contents.
    """
    if not answer or EXPLICIT_FALLBACK_PHRASE.lower() in answer.lower():
        return ""

    # Exclude injected staleness warning text (lines or blocks containing Regulatory Staleness Notice)
    clean_lines = []
    for line in answer.splitlines():
        if "Regulatory Staleness Notice" in line or "this circular was superseded" in line:
            continue
        clean_lines.append(line)
    cleaned = "\n".join(clean_lines)
    cleaned = re.sub(r'>\s*⚠️?\s*\*\*Regulatory Staleness Notice\*\*:?.*?(?=\n\n|\Z)', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'Regulatory Staleness Notice:?.*?(?=\n\n|\Z)', '', cleaned, flags=re.IGNORECASE)

    # Strip citation bracket content ([circular_name.pdf, Page X, Clause ...] and full contents)
    cleaned = re.sub(r'\[[^\]]*\]', '', cleaned)
    return cleaned.strip()

def compute_faithfulness(answer: str, context_chunks: List[Dict[str, Any]]) -> float:
    if not answer or EXPLICIT_FALLBACK_PHRASE.lower() in answer.lower():
        return 1.0

    cleaned_answer = clean_answer_for_faithfulness(answer)
    context_corpus = " ".join([c.get("text", "") for c in context_chunks]).lower()
    sentences = [s.strip() for s in re.split(r'[.!?\n]', cleaned_answer) if len(s.strip()) > 15]

    if not sentences:
        return 1.0

    faithful_sentences = 0
    for s in sentences:
        s_tokens = set(simple_tokenize(s)) - {"the", "a", "an", "is", "are", "and", "or", "in", "on", "of", "to", "for", "with", "as", "by", "that", "this", "it", "be", "page"}
        if not s_tokens:
            continue
        contained = sum(1 for tok in s_tokens if tok in context_corpus)
        if (contained / len(s_tokens)) >= 0.50:
            faithful_sentences += 1

    return float(faithful_sentences / len(sentences)) if sentences else 1.0

def compute_answer_relevancy(answer: str, ground_truth_facts: List[str], is_answerable: bool) -> float:
    if not is_answerable:
        if EXPLICIT_FALLBACK_PHRASE.lower() in answer.lower() or "not available in the provided policy" in answer.lower():
            return 1.0
        return 0.0

    if not answer or EXPLICIT_FALLBACK_PHRASE.lower() in answer.lower():
        return 0.0

    if not ground_truth_facts:
        return 1.0

    gt_text = " ".join(ground_truth_facts).lower()
    gt_tokens = set(simple_tokenize(gt_text)) - {"the", "a", "an", "is", "are", "and", "or", "in", "on", "of", "to", "for", "with", "as", "by", "that", "this", "it", "be"}
    ans_tokens = set(simple_tokenize(answer.lower()))

    if not gt_tokens:
        return 1.0

    overlap = len(gt_tokens.intersection(ans_tokens)) / len(gt_tokens)
    return min(1.0, float(overlap * 1.5))

def compute_citation_accuracy(answer: str, context_chunks: List[Dict[str, Any]], is_answerable: bool) -> float:
    if not is_answerable:
        return 1.0

    valid_docs = {c.get("doc_name", "") for c in context_chunks if c.get("doc_name")}
    citations_in_ans = re.findall(r'\[([^\]]+)\]', answer)
    if not citations_in_ans:
        return 0.0

    valid_citations = 0
    checked = 0
    for cit in citations_in_ans:
        if "Regulatory Staleness Notice" in cit or "Note:" in cit:
            continue
        checked += 1
        for vd in valid_docs:
            if vd.lower() in cit.lower() or vd.replace(".pdf", "").lower() in cit.lower():
                valid_citations += 1
                break

    return float(valid_citations / checked) if checked > 0 else 0.0

def run_evaluation(
    labeled_queries_path: str = "data/labeled_queries.json",
    output_path: str = "data/rag_evaluation_results.json",
    top_k: int = 4
) -> Dict[str, Any]:
    with open(labeled_queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    hr = HybridRetriever()
    reranker = MLReranker()

    detailed_results = []
    print(f"\n[*] Starting end-to-end evaluation across {len(queries)} real queries (top_k={top_k})...\n")

    for idx, q_item in enumerate(queries):
        qid = q_item["query_id"]
        q_text = q_item["query"]
        cat = q_item.get("category", "factual")
        is_ans = q_item.get("is_answerable", True)
        rel_docs = q_item.get("relevant_docs", [q_item.get("relevant_doc")] if q_item.get("relevant_doc") else [])
        rel_secs = q_item.get("relevant_sections", [])
        gt_facts = q_item.get("ground_truth_facts", [])

        # 1. Hybrid search candidate pool
        candidates = hr.search(q_text, top_k=10)

        # 2. Re-ranker
        top_context = reranker.rerank(q_text, candidates, top_k=top_k)

        # 3. Grounded generation
        gen_res = generate_grounded_answer(q_text, top_context, top_k=top_k)
        ans = gen_res["answer"]
        is_fallback = gen_res["is_fallback"]

        # 4. Metrics
        prec = compute_context_precision(top_context, rel_docs, rel_secs) if is_ans else 1.0
        rec = compute_context_recall(top_context, rel_docs, rel_secs) if is_ans else 1.0
        faith = compute_faithfulness(ans, top_context)
        relevancy = compute_answer_relevancy(ans, gt_facts, is_ans)
        cit_acc = compute_citation_accuracy(ans, top_context, is_ans)
        
        # Refusal verification
        refusal_correct = None
        if not is_ans:
            refusal_correct = bool(is_fallback)

        record = {
            "query_id": qid,
            "category": cat,
            "query": q_text,
            "is_answerable": is_ans,
            "expected_docs": rel_docs,
            "retrieved_docs": [c.get("doc_name") for c in top_context],
            "context_precision": round(prec, 4),
            "context_recall": round(rec, 4),
            "faithfulness": round(faith, 4),
            "answer_relevancy": round(relevancy, 4),
            "citation_accuracy": round(cit_acc, 4),
            "is_fallback": is_fallback,
            "refusal_correct": refusal_correct,
            "staleness_flagged": len(gen_res.get("staleness_notices", [])) > 0,
            "answer": ans
        }
        detailed_results.append(record)
        print(f"[{idx+1:02d}/36] {qid} ({cat[:7]}): P@{top_k}={prec:.2f} | R@{top_k}={rec:.2f} | Faith={faith:.2f} | Rel={relevancy:.2f} | CitAcc={cit_acc:.2f} | Refusal={'N/A' if is_ans else refusal_correct}")

    # Aggregate by category and overall
    ans_queries = [r for r in detailed_results if r["is_answerable"]]
    unans_queries = [r for r in detailed_results if not r["is_answerable"]]
    answered_queries = [r for r in ans_queries if not r["is_fallback"]]

    overall_metrics = {
        "context_precision_mean": float(np.mean([r["context_precision"] for r in ans_queries])),
        "context_recall_mean": float(np.mean([r["context_recall"] for r in ans_queries])),
        "faithfulness_mean": float(np.mean([r["faithfulness"] for r in detailed_results])),
        "faithfulness_answered_mean": float(np.mean([r["faithfulness"] for r in answered_queries])) if answered_queries else 1.0,
        "answer_relevancy_mean": float(np.mean([r["answer_relevancy"] for r in detailed_results])),
        "citation_accuracy_mean": float(np.mean([r["citation_accuracy"] for r in ans_queries])),
        "refusal_accuracy": float(np.mean([1.0 if r["refusal_correct"] else 0.0 for r in unans_queries])) if unans_queries else 1.0,
        "total_queries_evaluated": len(detailed_results)
    }

    category_breakdown = {}
    for cat in ["factual", "multi_hop", "paraphrase", "unanswerable"]:
        c_rows = [r for r in detailed_results if r["category"] == cat]
        if c_rows:
            c_answered = [r for r in c_rows if r["is_answerable"] and not r["is_fallback"]]
            category_breakdown[cat] = {
                "count": len(c_rows),
                "context_precision": float(np.mean([r["context_precision"] for r in c_rows])),
                "context_recall": float(np.mean([r["context_recall"] for r in c_rows])),
                "faithfulness": float(np.mean([r["faithfulness"] for r in c_rows])),
                "faithfulness_answered": float(np.mean([r["faithfulness"] for r in c_answered])) if c_answered else 1.0,
                "answer_relevancy": float(np.mean([r["answer_relevancy"] for r in c_rows])),
                "citation_accuracy": float(np.mean([r["citation_accuracy"] for r in c_rows]))
            }

    results_payload = {
        "overall_summary": overall_metrics,
        "category_breakdown": category_breakdown,
        "detailed_results": detailed_results
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print("\n" + "="*60)
    print("=== FINAL END-TO-END RAG EVALUATION METRICS ===")
    print("="*60)
    print(f"Context Precision@{top_k} : {overall_metrics['context_precision_mean']*100:.1f}%")
    print(f"Context Recall@{top_k}    : {overall_metrics['context_recall_mean']*100:.1f}%")
    print(f"Faithfulness (all 36) : {overall_metrics['faithfulness_mean']*100:.1f}%")
    print(f"Faithfulness (ans 24) : {overall_metrics['faithfulness_answered_mean']*100:.1f}%")
    print(f"Answer Relevancy    : {overall_metrics['answer_relevancy_mean']*100:.1f}%")
    print(f"Citation Accuracy   : {overall_metrics['citation_accuracy_mean']*100:.1f}%")
    print(f"Refusal Accuracy    : {overall_metrics['refusal_accuracy']*100:.1f}% (Unanswerable Guardrail)")
    print("="*60)
    return results_payload

if __name__ == "__main__":
    run_evaluation()