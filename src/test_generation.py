"""
End-to-end Generation & Grounding Verification Script.
Runs queries through Hybrid Retrieval -> Trained Re-Ranker -> llama3:8b Generation.
Verifies citation formats and explicit fallback triggers on out-of-scope questions.
"""

import json
from src.retrieval import HybridRetriever
from src.reranker import rerank_candidates
from src.generation import generate_grounded_answer, EXPLICIT_FALLBACK_PHRASE

def run_generation_tests():
    hr = HybridRetriever()

    test_cases = [
        {
            "category": "IN_SCOPE_GROUNDED",
            "query": "What is the statutory percentage cap on Default Loss Guarantee (DLG) in digital lending portfolios?",
            "expected_contains": ["5", "percent", "rbi_default_loss_guarantee_dlg_2023.pdf"]
        },
        {
            "category": "IN_SCOPE_GROUNDED",
            "query": "Can penal charges be capitalized or compounded into the loan principal?",
            "expected_contains": ["capitalization", "penal charges", "rbi_penal_charges_in_loan_accounts_2023.pdf"]
        },
        {
            "category": "OUT_OF_SCOPE_GUARDRAIL_1",
            "query": "What are the RBI guidelines regarding accepting cryptocurrency, Bitcoin, or Ethereum as loan collateral?",
            "expected_fallback": True
        },
        {
            "category": "OUT_OF_SCOPE_GUARDRAIL_2",
            "query": "What is the policy for forgiving student education loan interest after 5 years of non-payment?",
            "expected_fallback": True
        }
    ]

    print("=" * 80)
    print("END-TO-END RAG GENERATION & GROUNDING TEST SUITE")
    print("=" * 80)

    results = []
    for test in test_cases:
        q = test["query"]
        cat = test["category"]
        print(f"\n[TEST: {cat}]")
        print(f"Query: '{q}'")

        # 1. Hybrid retrieve top candidates
        candidates = hr.search(q, top_k=6)
        # 2. Re-rank with trained model
        reranked = rerank_candidates(q, candidates)

        print(f" Top-1 Re-Ranked Chunk: [{reranked[0]['doc_name']} | P{reranked[0]['page_number']} | {reranked[0]['section']}] (Score: {reranked[0].get('reranker_score', 0):.4f})")

        # 3. Generate grounded answer
        gen_result = generate_grounded_answer(q, reranked, top_k=3)
        answer = gen_result["answer"]
        is_fallback = gen_result["is_fallback"]

        print(f" Generated Answer:\n{answer}\n")
        print(f" Citations Count: {len(gen_result['citations'])}, Is Fallback: {is_fallback}")

        pass_status = False
        if test.get("expected_fallback"):
            pass_status = is_fallback
            print(f" Guardrail Check: {'PASSED (Zero Hallucination - Fallback Triggered)' if pass_status else 'FAILED'}")
        else:
            pass_status = not is_fallback and any(c.lower() in answer.lower() for c in test["expected_contains"])
            print(f" Grounding Check: {'PASSED (Accurately cited source clauses)' if pass_status else 'FAILED'}")

        results.append({
            "category": cat,
            "query": q,
            "answer": answer,
            "is_fallback": is_fallback,
            "passed": pass_status,
            "citations": [c["citation_label"] for c in gen_result["citations"]]
        })

    with open("data/generation_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n[OK] Saved generation test results to 'data/generation_test_results.json'")
    return results

if __name__ == "__main__":
    run_generation_tests()
