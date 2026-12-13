"""
Loan Policy RAG Assistant - FastAPI REST Application
Exposes the verified RBI lending policy compliance pipeline as production REST endpoints.
Features:
  - Input validation via Pydantic schemas
  - Health check endpoint (GET /health) verifying vector store, re-ranker, and Ollama inference
  - Grounded compliance query endpoint (POST /query) with citations and regulatory staleness warnings
  - Document catalog endpoint (GET /documents) listing active & superseded RBI circulars
  - Interactive OpenAPI Swagger documentation at /docs
"""

import os
import hmac
import requests
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, HTTPException, Header, Query as FastAPIQuery, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.retrieval import HybridRetriever
from src.reranker import MLReranker
from src.generation import (
    generate_grounded_answer,
    detect_language,
    translate_query_to_english,
    OLLAMA_BASE_URL,
    LLM_MODEL,
    SUPERSEDED_CATALOG
)
from src.agentic import get_agentic_workflow

# ---------------------------------------------------------------------------
# Pydantic Schemas for Input Validation & Data Contracts
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Regulatory policy question in English, Kannada, or Hindi.",
        examples=["What is the maximum cap on Default Loss Guarantee (FLDG) in digital lending under RBI guidelines?"]
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of re-ranked regulatory chunks to feed as context (1 to 10)."
    )
    enable_reranker: bool = Field(
        default=True,
        description="Whether to execute the trained supervised ML re-ranking classifier on the retrieval candidate pool."
    )
    model: str = Field(
        default="llama3:latest",
        description="Ollama generator LLM model tag available on the inference host."
    )

class CitationItem(BaseModel):
    doc_name: str
    page_number: int
    section: Optional[str] = ""
    status: str
    is_superseded: bool
    citation_label: str

class StalenessNotice(BaseModel):
    doc_name: str
    status: str
    superseded_by: str
    note: str

class QueryResponse(BaseModel):
    query: str
    detected_language: str
    translated_query: Optional[str] = None
    answer: str
    english_answer: Optional[str] = None
    is_fallback: bool
    citations: List[CitationItem]
    staleness_notices: List[StalenessNotice]
    retrieval_count: int

class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    vector_store_chunks: int
    reranker_loaded: bool
    ollama_online: bool
    ollama_url: str
    default_model: str

class DocumentItem(BaseModel):
    doc_name: str
    title: str
    year: int
    status: str
    superseded_by: Optional[str] = None

class AgenticQueryRequest(QueryRequest):
    workflow_id: Optional[str] = Field(default=None, max_length=100)

class HumanReviewRequest(BaseModel):
    decision: Literal["approve", "reject", "research_more"]
    comment: str = Field(default="", max_length=1000)

# ---------------------------------------------------------------------------
# Lifespan Management (Singleton Pipeline Loading)
# ---------------------------------------------------------------------------

retriever_instance: Optional[HybridRetriever] = None
reranker_instance: Optional[MLReranker] = None

def get_retriever() -> HybridRetriever:
    global retriever_instance
    if retriever_instance is None:
        retriever_instance = HybridRetriever()
    return retriever_instance

def get_reranker() -> MLReranker:
    global reranker_instance
    if reranker_instance is None:
        reranker_instance = MLReranker()
    return reranker_instance

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm and initialize retrieval engine and ML re-ranker on startup."""
    global retriever_instance, reranker_instance
    print("[*] Initializing Loan Policy RAG Assistant pipeline...", flush=True)
    retriever_instance = HybridRetriever()
    reranker_instance = MLReranker()
    print(f"[OK] Pipeline loaded with {len(retriever_instance.chunks)} corpus chunks and trained ML Re-Ranker.", flush=True)
    yield
    print("[*] Shutting down Loan Policy RAG Assistant API.", flush=True)

# ---------------------------------------------------------------------------
# FastAPI App Setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Loan Policy RAG Assistant API",
    description=(
        "Enterprise REST API for querying Reserve Bank of India (RBI) lending guidelines and credit policies. "
        "Powered by Dense + BM25 Hybrid Retrieval, a trained Supervised ML Re-Ranker, "
        "Regulatory Staleness Awareness, and Multilingual (Kannada & Hindi) query support."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for downstream web/mobile services
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Info"])
def root_info():
    """Returns basic service metadata and links to interactive OpenAPI documentation."""
    return {
        "service": "Loan Policy RAG Assistant REST API",
        "version": "1.0.0",
        "documentation": "/docs",
        "openapi_schema": "/openapi.json",
        "health_check": "/health",
        "endpoints": {
            "POST /query": "Submit a regulatory question for grounded synthesis with citations",
            "POST /agentic/query": "Start a LangGraph agentic regulatory workflow",
            "GET /agentic/workflows/{workflow_id}": "Read persisted workflow status and trace",
            "POST /agentic/workflows/{workflow_id}/review": "Submit authorized human-review decision",
            "GET /health": "Verify operational readiness of the pipeline and inference engine",
            "GET /documents": "List cataloged RBI circulars with regulatory lifecycle status"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """
    Checks operational health of the RAG pipeline:
    - Verifies BM25/vector store chunks are loaded (511 chunks)
    - Verifies the ML Re-ranker model is loaded
    - Pings Ollama inference daemon to verify reachability
    """
    retriever = get_retriever()
    reranker = get_reranker()
    chunk_count = len(getattr(retriever, "chunks", []))
    reranker_ok = getattr(reranker, "model", None) is not None

    # Check Ollama status
    ollama_ok = False
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2.0)
        ollama_ok = (r.status_code == 200)
    except Exception:
        ollama_ok = False

    is_ready = (chunk_count > 0) and reranker_ok
    overall_status = "healthy" if (is_ready and ollama_ok) else ("degraded" if is_ready else "unhealthy")

    return HealthResponse(
        status=overall_status,
        pipeline_ready=is_ready,
        vector_store_chunks=chunk_count,
        reranker_loaded=reranker_ok,
        ollama_online=ollama_ok,
        ollama_url=OLLAMA_BASE_URL,
        default_model="llama3:latest"
    )

@app.post("/query", response_model=QueryResponse, tags=["Query"])
def query_policy(request: QueryRequest):
    """
    Exposes the existing grounded query pipeline as a REST endpoint:
    1. Detects language (English, Kannada, Hindi)
    2. Translates Indic query to English while preserving banking acronyms
    3. Retrieves candidate chunks via Dense Semantic + Lexical BM25 search
    4. Re-ranks candidates using the trained supervised ML re-ranker
    5. Detects regulatory staleness (flags superseded circulars like DLG 2023 / DLG 2022)
    6. Generates grounded answer with strict bracket citations [Doc, Page X]
    7. Back-translates to source language if required
    """
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty.")

    detected_lang = detect_language(user_query)
    effective_query = user_query

    # Step 1: Language handling
    if detected_lang != "english":
        try:
            effective_query = translate_query_to_english(user_query, detected_lang, model=request.model)
        except Exception as e:
            # If translation fails, proceed with raw query
            effective_query = user_query

    # Step 2: Retrieval & Re-ranking using existing components
    retriever = get_retriever()
    reranker = get_reranker()

    # Retrieve candidate pool
    candidate_chunks = retriever.search(effective_query, top_k=10)

    # Re-rank using trained ML model if enabled
    if request.enable_reranker:
        final_context = reranker.rerank(effective_query, candidate_chunks, top_k=request.top_k)
    else:
        final_context = candidate_chunks[:request.top_k]

    # Step 3: Grounded Generation
    try:
        res = generate_grounded_answer(
            query=user_query,
            context_chunks=final_context,
            top_k=request.top_k,
            model=request.model,
            english_query=effective_query
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Inference engine failure: {str(e)}. Please verify Ollama is running at {OLLAMA_BASE_URL}."
        )

    is_fallback = res.get("is_fallback", False)
    citations = [] if is_fallback else res.get("citations", [])
    staleness_notices = [] if is_fallback else res.get("staleness_notices", [])

    return QueryResponse(
        query=res["query"],
        detected_language=res["detected_language"],
        translated_query=res["translated_query"] if res["detected_language"] != "english" else None,
        answer=res["answer"],
        english_answer=res.get("english_answer"),
        is_fallback=is_fallback,
        citations=citations,
        staleness_notices=staleness_notices,
        retrieval_count=len(final_context)
    )

@app.post("/agentic/query", tags=["Agentic RAG"])
def agentic_query(request: AgenticQueryRequest):
    """Starts the stateful LangGraph workflow; ambiguous/high-risk questions pause for review."""
    try:
        return get_agentic_workflow().run(request.query.strip(), request.workflow_id)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Agentic workflow is unavailable; verify local dependencies and checkpoint storage.") from exc

@app.get("/agentic/workflows/{workflow_id}", tags=["Agentic RAG"])
def agentic_workflow_status(workflow_id: str):
    try:
        result = get_agentic_workflow().status(workflow_id)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Workflow store is unavailable.") from exc
    if result["status"] == "not_found":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow not found.")
    return result

@app.post("/agentic/workflows/{workflow_id}/review", tags=["Agentic RAG"])
def submit_human_review(workflow_id: str, review: HumanReviewRequest, x_reviewer_token: Optional[str] = Header(default=None)):
    """Resumes an interrupted workflow. A reviewer token must be configured in the environment."""
    expected_token = os.getenv("REVIEWER_TOKEN")
    if not expected_token:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Human review is not configured.")
    if not x_reviewer_token or not hmac.compare_digest(x_reviewer_token.encode(), expected_token.encode()):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Reviewer authorization failed.")
    try:
        return get_agentic_workflow().resume(workflow_id, review.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Workflow could not be resumed.") from exc

@app.get("/documents", response_model=List[DocumentItem], tags=["Documents"])
def list_regulatory_documents():
    """Returns the catalog of official RBI circulars currently indexed in the knowledge base."""
    return [
        DocumentItem(
            doc_name="rbi_digital_lending_guidelines_2022.pdf",
            title="Guidelines on Digital Lending (RBI/2022-23/111)",
            year=2022,
            status="superseded",
            superseded_by="Reserve Bank of India (Digital Lending) Directions, 2025"
        ),
        DocumentItem(
            doc_name="rbi_default_loss_guarantee_dlg_2023.pdf",
            title="Guidelines on Default Loss Guarantee (DLG) in Digital Lending (RBI/2023-24/41)",
            year=2023,
            status="superseded",
            superseded_by="Reserve Bank of India (Digital Lending) Directions, 2025"
        ),
        DocumentItem(
            doc_name="rbi_consumer_credit_risk_weights_2023.pdf",
            title="Regulatory Measures towards Consumer Credit and Bank Credit to NBFCs",
            year=2023,
            status="current",
            superseded_by=None
        ),
        DocumentItem(
            doc_name="rbi_penal_charges_in_loan_accounts_2023.pdf",
            title="Fair Lending Practice - Penal Charges in Loan Accounts (RBI/2023-24/53)",
            year=2023,
            status="current",
            superseded_by=None
        ),
        DocumentItem(
            doc_name="rbi_fair_practices_code_lenders.pdf",
            title="Guidelines on Fair Practices Code for Lenders",
            year=2014,
            status="current",
            superseded_by=None
        )
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
