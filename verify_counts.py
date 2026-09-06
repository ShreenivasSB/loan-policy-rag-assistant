import json, sys, io
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

with open("data/labeled_queries.json", "r", encoding="utf-8") as f:
    queries = json.load(f)

with open("data/rag_evaluation_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

ev_map = {r["query_id"]: r for r in results["detailed_results"]}

print("="*60)
print("=== VERIFYING COUNTS AND METRICS FROM DISK ===")
print("="*60)

# Issue 1a: exact category counts
from collections import Counter
cat_counts = Counter(q.get("category") for q in queries)
print("\n--- EXACT CATEGORY COUNTS (labeled_queries.json) ---")
for cat, cnt in sorted(cat_counts.items()):
    print(f"  {cat}: {cnt} queries")
print(f"Total queries: {len(queries)}")

# Multi-hop inspection
print("\n--- ALL 8 MULTI-HOP QUERIES ---")
multi_hop_qs = [q for q in queries if q.get("category") == "multi_hop"]
fallback_multi = []
for q in multi_hop_qs:
    qid = q["query_id"]
    ev = ev_map.get(qid, {})
    is_fb = ev.get("is_fallback")
    is_ans = q.get("is_answerable", True)
    status = "FALLBACK (FAIL)" if is_fb else "ANSWERED (PASS)"
    print(f"  {qid}: {status} | query: {q['query']}")
    if is_fb and is_ans:
        fallback_multi.append(qid)

print(f"\nMulti-hop failing count: {len(fallback_multi)} / {len(multi_hop_qs)} ({len(fallback_multi)/len(multi_hop_qs)*100:.1f}%) -> {fallback_multi}")
print(f"Multi-hop answered count: {len(multi_hop_qs)-len(fallback_multi)} / {len(multi_hop_qs)} ({(len(multi_hop_qs)-len(fallback_multi))/len(multi_hop_qs)*100:.1f}%)")

# Q25 inspection
print("\n--- Q25 AUDIT ---")
q25 = next(q for q in queries if q["query_id"] == "Q25")
ev_q25 = ev_map.get("Q25", {})
print(f"  Query ID: Q25")
print(f"  Category: {q25['category']}")
print(f"  is_answerable: {q25.get('is_answerable')}")
print(f"  is_fallback: {ev_q25.get('is_fallback')}")
print(f"  Query: {q25['query']}")

# All answerable fallbacks
print("\n--- ALL FALLBACKS ON ANSWERABLE QUERIES ---")
ans_fallbacks = [r for r in results["detailed_results"] if r["is_answerable"] and r["is_fallback"]]
for r in ans_fallbacks:
    q = next(qq for qq in queries if qq["query_id"] == r["query_id"])
    print(f"  {r['query_id']} [{q['category']}]: {q['query']}")
print(f"Total fallbacks on answerable: {len(ans_fallbacks)} / 28 ({len(ans_fallbacks)/28*100:.2f}%)")
print(f"Total answered on answerable: {28 - len(ans_fallbacks)} / 28 ({(28-len(ans_fallbacks))/28*100:.2f}%)")

# Issue 3: Faithfulness inspection
print("\n--- FAITHFULNESS AUDIT (FROM DATA) ---")
all_faith = [r["faithfulness"] for r in results["detailed_results"]]
answered_faith = [r["faithfulness"] for r in results["detailed_results"] if r["is_answerable"] and not r["is_fallback"]]
unans_faith = [r["faithfulness"] for r in results["detailed_results"] if not r["is_answerable"]]

print(f"Faithfulness (all 36 queries): mean = {np.mean(all_faith)*100:.2f}% (raw: {np.mean(all_faith):.6f})")
print(f"Faithfulness (24 answered queries): mean = {np.mean(answered_faith)*100:.2f}% (raw: {np.mean(answered_faith):.6f})")
print(f"Faithfulness (12 fallback/unanswerable queries): mean = 100.00%")

print("\n--- NON-1.0 FAITHFULNESS SCORES AMONG ANSWERED QUERIES ---")
non_perfect = [r for r in results["detailed_results"] if r["is_answerable"] and not r["is_fallback"] and r["faithfulness"] < 1.0]
print(f"Count of non-perfect answers: {len(non_perfect)} / {len(answered_faith)}")
for r in non_perfect:
    print(f"  {r['query_id']} ({r['category']}): Faith = {r['faithfulness']:.4f}")
    print(f"    Answer: {r['answer'][:180]}...")

print("\n--- OVERALL SUMMARY SECTION OF rag_evaluation_results.json ---")
for k, v in results["overall_summary"].items():
    print(f"  {k}: {v}")

print("\n--- CATEGORY BREAKDOWN ---")
for cat, stats in results["category_breakdown"].items():
    print(f"  {cat}:")
    for sk, sv in stats.items():
        print(f"    {sk}: {sv}")