"""
Compares Pure Dense Retrieval vs. BM25 Lexical Retrieval vs. Hybrid RRF
to identify concrete failure modes where dense semantic search underperforms.
"""

from src.retrieval import HybridRetriever

def run_baseline_comparison():
    hr = HybridRetriever()

    test_queries = [
        {
            "query": "What is the penalty compensation per day of delay for returning original property title documents beyond 30 days?",
            "expected_doc": "rbi_fair_practices_code_lenders.pdf",
            "expected_sec": "Section 4: Release of Collateral Securities and Property Documents",
            "key_fact": "Rs 5,000 for each day of delay beyond 30 days"
        },
        {
            "query": "What is the statutory percentage cap on Default Loss Guarantee (DLG) or FLDG in digital lending?",
            "expected_doc": "rbi_default_loss_guarantee_dlg_2023.pdf",
            "expected_sec": "Section 2: Statutory Portfolio Cap of Five Percent (5%)",
            "key_fact": "5.00% (five percent)"
        },
        {
            "query": "Can penal charges be capitalized or compounded into the loan principal?",
            "expected_doc": "rbi_penal_charges_in_loan_accounts_2023.pdf",
            "expected_sec": "Section 2: Capitalization Restrictions and Compounding Safeguards",
            "key_fact": "no capitalization of penal charges"
        },
        {
            "query": "What are the hours during which digital loan recovery agents are prohibited from contacting borrowers?",
            "expected_doc": "rbi_digital_lending_guidelines_2022.pdf",
            "expected_sec": "Section 7: Code of Conduct for Recovery and Harassment Prevention",
            "key_fact": "before 8:00 AM and after 7:00 PM"
        }
    ]

    print("=" * 80)
    print("BASELINE RETRIEVAL BENCHMARK: DENSE vs. BM25 vs. HYBRID")
    print("=" * 80)

    for case in test_queries:
        q = case["query"]
        print(f"\n[QUERY] '{q}'")
        print(f" Target Section: {case['expected_sec']} ({case['expected_doc']})")
        
        dense_results = hr.dense_search(q, top_k=5)
        bm25_results = hr.bm25_search(q, top_k=5)
        hybrid_results = hr.search(q, top_k=5)
        
        # Check rank of target in dense vs bm25 vs hybrid
        def find_rank(results, expected_sec):
            for r_idx, r in enumerate(results):
                if expected_sec in r.get("section", "") or expected_sec.split(":")[0] in r.get("section", ""):
                    return r_idx + 1, r
            return None, None
            
        d_rank, d_chunk = find_rank(dense_results, case["expected_sec"])
        b_rank, b_chunk = find_rank(bm25_results, case["expected_sec"])
        h_rank, h_chunk = find_rank(hybrid_results, case["expected_sec"])
        
        print(f" -> Dense Rank : {d_rank if d_rank else '>5'} (Top result: {dense_results[0]['section']} [{dense_results[0]['similarity']:.4f}])")
        print(f" -> BM25 Rank  : {b_rank if b_rank else '>5'} (Top result: {bm25_results[0]['section']} [{bm25_results[0]['bm25_score']:.4f}])")
        print(f" -> Hybrid Rank: {h_rank if h_rank else '>5'} (Top result: {hybrid_results[0]['section']} [{hybrid_results[0]['blended_score']:.4f}])")
        
        if d_rank and b_rank and b_rank < d_rank:
            print(f" [!] CONCRETE FAILURE MODE DETECTED: BM25/Hybrid rank {b_rank} beats Dense rank {d_rank}!")
            print(f"     Target clause: '{case['key_fact']}'")

if __name__ == "__main__":
    run_baseline_comparison()
