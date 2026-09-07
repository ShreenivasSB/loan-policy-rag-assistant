"""
Automated Verification Suite for Loan Policy RAG Assistant FastAPI REST API
Runs 5 core verification scenarios using FastAPI TestClient:
1. Health check (GET /health)
2. Real compliance query with citations & staleness warning (POST /query)
3. Unanswerable-guardrail refusal test (POST /query)
4. Multilingual Indic query test (POST /query)
5. Input-validation error handling (POST /query with < 3 chars)
"""

import sys
import io

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import json
from fastapi.testclient import TestClient
from api import app

def run_tests():
    print("=" * 70)
    print("🚀 STARTING FASTAPI AUTOMATED VERIFICATION SUITE")
    print("=" * 70)

    # Use context manager so lifespan (startup/shutdown) executes properly
    with TestClient(app) as client:

        # -------------------------------------------------------------
        # TEST 1: Health Check Endpoint
        # -------------------------------------------------------------
        print("\n[TEST 1] Checking GET /health ...")
        resp = client.get("/health")
        assert resp.status_code == 200, f"Health check failed: {resp.status_code} - {resp.text}"
        data = resp.json()
        print("  Status Code:", resp.status_code)
        print("  Response:", json.dumps(data, indent=2))
        assert data["pipeline_ready"] is True, "Pipeline is not marked ready"
        assert data["vector_store_chunks"] == 511, f"Expected 511 chunks, got {data['vector_store_chunks']}"
        assert data["reranker_loaded"] is True, "ML Re-ranker not loaded"
        assert data["ollama_online"] is True, "Local Ollama daemon is offline"
        assert data["status"] == "healthy", f"Expected 'healthy', got '{data['status']}'"
        print("  ✅ TEST 1 PASSED: Health check confirmed operational (511 chunks, ML Re-ranker active, Ollama online).")

        # -------------------------------------------------------------
        # TEST 2: Real Compliance Query (Citation + Staleness Notice)
        # -------------------------------------------------------------
        print("\n[TEST 2] Testing POST /query with FLDG Regulatory Question ...")
        payload = {
            "query": "What is the maximum cap on Default Loss Guarantee (FLDG) in digital lending under RBI guidelines?",
            "top_k": 4,
            "enable_reranker": True,
            "model": "llama3:latest"
        }
        resp = client.post("/query", json=payload)
        assert resp.status_code == 200, f"Query failed: {resp.status_code} - {resp.text}"
        data = resp.json()
        print("  Status Code:", resp.status_code)
        print(f"  Query: {data['query']}")
        print(f"  Detected Language: {data['detected_language']}")
        print(f"  Answer:\n{data['answer']}")
        print(f"  Is Fallback: {data['is_fallback']}")
        print(f"  Citations ({len(data['citations'])}):")
        for cit in data["citations"]:
            print(f"    - {cit['citation_label']} | Status: {cit['status']} | Superseded: {cit['is_superseded']}")
        print(f"  Staleness Notices ({len(data['staleness_notices'])}):")
        for st in data["staleness_notices"]:
            print(f"    - Circular: {st['doc_name']} | Deprecated By: {st['superseded_by']}")

        assert data["is_fallback"] is False, "Expected answered query, but got fallback"
        assert len(data["citations"]) > 0, "Expected at least one citation"
        assert any("default_loss_guarantee" in c["doc_name"] for c in data["citations"]), "Expected DLG citation"
        assert len(data["staleness_notices"]) > 0, "Expected staleness notice for DLG 2023 circular"
        assert any("2025" in s["superseded_by"] for s in data["staleness_notices"]), "Expected 2025 Directions notice"
        print("  ✅ TEST 2 PASSED: Compliant answer generated with strict citations and regulatory staleness notice.")

        # -------------------------------------------------------------
        # TEST 3: Unanswerable Guardrail Refusal Test
        # -------------------------------------------------------------
        print("\n[TEST 3] Testing POST /query with Out-of-Scope Question (Gold Crop Loan LTV) ...")
        payload = {
            "query": "What is the maximum Loan-to-Value (LTV) ratio permitted for agricultural crop loans against gold jewellery?",
            "top_k": 4,
            "enable_reranker": True,
            "model": "llama3:latest"
        }
        resp = client.post("/query", json=payload)
        assert resp.status_code == 200, f"Guardrail test failed: {resp.status_code} - {resp.text}"
        data = resp.json()
        print("  Status Code:", resp.status_code)
        print(f"  Answer: {data['answer']}")
        print(f"  Is Fallback: {data['is_fallback']}")
        print(f"  Citations: {data['citations']}")

        assert data["is_fallback"] is True, "Guardrail refusal failed to trigger fallback flag"
        assert "not available in the provided policy" in data["answer"].lower(), "Explicit fallback refusal phrase missing"
        assert len(data["citations"]) == 0, "Citations should be empty on refusal"
        print("  ✅ TEST 3 PASSED: Out-of-scope query cleanly triggered explicit refusal guardrail.")

        # -------------------------------------------------------------
        # TEST 4: Multilingual Query (Kannada)
        # -------------------------------------------------------------
        print("\n[TEST 4] Testing POST /query with Kannada Query ...")
        kannada_q = "ಡಿಜಿಟಲ್ ಸಾಲ ನೀಡುವಿಕೆಯಲ್ಲಿ ಡೀಫಾಲ್ಟ್ ನಷ್ಟ ಖಾತರಿಯ (FLDG) ಗರಿಷ್ಠ ಮಿತಿ ಎಷ್ಟು?"
        payload = {
            "query": kannada_q,
            "top_k": 4,
            "enable_reranker": True,
            "model": "llama3:latest"
        }
        resp = client.post("/query", json=payload)
        assert resp.status_code == 200, f"Multilingual test failed: {resp.status_code} - {resp.text}"
        data = resp.json()
        print("  Status Code:", resp.status_code)
        print(f"  Detected Language: {data['detected_language']}")
        print(f"  Translated Query: {data['translated_query']}")
        print(f"  Answer:\n{data['answer']}")
        print(f"  English Synthesis:\n{data.get('english_answer')}")

        assert data["detected_language"] == "kannada", f"Expected kannada, got {data['detected_language']}"
        assert data["translated_query"] is not None, "Expected translated query for Indic input"
        assert len(data["answer"]) > 0, "Expected non-empty answer in response"
        print("  ✅ TEST 4 PASSED: Multilingual query detected, translated, synthesized, and back-translated.")

        # -------------------------------------------------------------
        # TEST 5: Input Validation Error Handling (Pydantic < 3 chars)
        # -------------------------------------------------------------
        print("\n[TEST 5] Testing POST /query with Invalid Input (< 3 chars) ...")
        payload = {
            "query": "hi",
            "top_k": 4
        }
        resp = client.post("/query", json=payload)
        print("  Status Code:", resp.status_code)
        print("  Response Detail:", resp.json())
        assert resp.status_code == 422, f"Expected 422 Unprocessable Entity, got {resp.status_code}"
        print("  ✅ TEST 5 PASSED: Pydantic schema successfully rejected query < 3 characters.")

        # -------------------------------------------------------------
        # TEST 6: Document Catalog (GET /documents)
        # -------------------------------------------------------------
        print("\n[TEST 6] Testing GET /documents ...")
        resp = client.get("/documents")
        assert resp.status_code == 200, f"Document catalog failed: {resp.status_code}"
        docs = resp.json()
        print(f"  Total Indexed Circulars: {len(docs)}")
        for d in docs:
            print(f"    - {d['doc_name']} ({d['year']}) -> {d['status'].upper()} (superseded by: {d.get('superseded_by')})")
        assert len(docs) == 5, f"Expected 5 circulars, got {len(docs)}"
        print("  ✅ TEST 6 PASSED: Catalog exposes all 5 official RBI circulars with regulatory status.")

    print("\n" + "=" * 70)
    print("🎉 ALL 6 AUTOMATED VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
