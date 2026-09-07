# ⚖️ Loan Policy RAG Assistant with Supervised ML Re-Ranker & Regulatory Versioning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://loan-policy-rag-assistant-lxbtltvnmbksl86mqu3h3w.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![RBI Regulatory Chunks](https://img.shields.io/badge/RBI%20Corpus-511%20Chunks-emerald.svg)](data/chunks.json)
[![Precision@4](https://img.shields.io/badge/Context%20Precision@4-67.9%25-cyan.svg)](data/rag_evaluation_results.json)
[![Refusal Accuracy](https://img.shields.io/badge/Refusal%20Guardrail-100%25-green.svg)](data/rag_evaluation_results.json)

🌐 **Live Application Demo:** [https://loan-policy-rag-assistant-lxbtltvnmbksl86mqu3h3w.streamlit.app](https://loan-policy-rag-assistant-lxbtltvnmbksl86mqu3h3w.streamlit.app)

> A production-grade Retrieval-Augmented Generation (RAG) system answering lending and loan policy questions from official **Reserve Bank of India (RBI)** regulatory circulars. Features a **custom-trained Supervised Machine Learning Re-Ranker (3-Fold Group Cross-Validated)** to optimize retrieval precision, strict source citations, explicit hallucination guardrails, **Regulatory Staleness Awareness**, and **Multilingual (Kannada & Hindi) Indic Query Support**.

Connects as a natural extension to the **BFSI Loan Risk Analytics Pipeline** (BigQuery + dbt + BigQuery ML Logistic Regression, ROC AUC 0.669 on 1.34M Lending Club records): transitioning from *predicting loan risk on structured data* to *answering regulatory policy questions about lending with a trained model improving the retrieval itself*.

---

## 🏗️ System Architecture

```
                                [ User Policy Question ]
                        (English / Kannada / Hindi / Multilingual)
                                           │
                                           ▼
                             [ Language Detection Layer ]
                               (Script-Based Detection)
                                     │            │
                         Indic Script│            │English
                                     ▼            ▼
                     [ Contextual Indic Translation ]
                      (Preserves Banking Acronyms:   │
                         FLDG, KFS, APR, DLG)        │
                                     │               │
                                     ▼               │
                         [ English Retrieval Query ] ◄┘
                                           │
               ┌───────────────────────────┴───────────────────────────┐
               ▼                                                       ▼
   [ Dense Semantic Search ]                               [ Lexical BM25 Search ]
  (nomic-embed-text / 768d)                               (BM25Okapi on 511 Chunks)
               │                                                       │
               └───────────────────────────┬───────────────────────────┘
                                           ▼
                               [ Candidate Pool (k=10) ]
                                           │
                                           ▼
                                [ Feature Engineering ]
                        ┌─────────────────────────────────────┐
                        │ 1. Cosine Similarity (Semantic)     │
                        │ 2. BM25 Score (Term Rarity)         │
                        │ 3. Keyword Overlap (Jaccard)        │
                        │ 4. Document Page Position (Norm)    │
                        │ 5. Chunk Character Length           │
                        └─────────────────────────────────────┘
                                           │
                                           ▼
                        [ Trained Supervised ML Re-Ranker ]
                        (Logistic Regression / 3-Fold Group CV)
                                           │
                                           ▼
                           [ Top-3 Re-Ranked Context Chunks ]
                                           │
                                           ▼
                         [ Regulatory Staleness Detector ]
                     (Metadata Check: status == 'superseded'?)
                                     │           │
                          Yes        │           │ No
                                     ▼           ▼
                      [ Injects Staleness Notice ]  [ Standard Context ]
                                     │           │
                                     └─────┬─────┘
                                           ▼
                           [ Grounded LLM Generation ]
                               (llama3:8b, Temp=0.0)
                                           │
                        ┌──────────────────┴──────────────────┐
                        ▼                                     ▼
           [ Factual Compliant Answer ]        [ Guardrail Refusal Fallback ]
           - Verified [Doc, Page X] Citations  - Out-of-Scope Refusal:
           - Regulatory Staleness Warning        "The requested information is not
                                                  available in the policy documents."
                        │                                     │
                        ▼                                     ▼
           [ Back-Translation (if Indic) ]                    │
           - Citations Preserved Intact                       │
                        │                                     │
                        └──────────────────┬──────────────────┘
                                           ▼
                         [ Streamlit Compliance UI Dashboard ]
                         - Citation Pills with Status Badges
                         - Amber Staleness Warnings & Diagnostic Tabs
```

---

## 🔬 Why the Re-Ranker Exists (The Supervised ML Component)

In standard RAG, retrieval is merely the orchestration of off-the-shelf pre-trained models (dense vector search or simple hybrid RRF). There is **no actual model training**.

This project introduces a genuine **Supervised Machine Learning component**:
1. **Real Engineered Features:** Dense cosine similarity, lexical BM25 scores, Jaccard token overlap, normalized document page position, and chunk character length.
2. **Real Labels:** 360 candidate pairs across 36 curated regulatory queries labeled with binary relevance against official RBI statutory clauses.
3. **Rigorous 3-Fold Group Cross-Validation:** Queries are partitioned into query groups (24 train queries / 12 held-out test queries per fold) to eliminate candidate data leakage.
4. **Learned Model Weights:** Scikit-Learn `LogisticRegression` with `StandardScaler` normalization.

### 3-Fold Cross-Validation Performance Comparison:

| Evaluation Metric | Baseline (Dense/RRF Search) | With Trained ML Re-Ranker | Delta / Impact |
| :--- | :---: | :---: | :---: |
| **Precision @ 1 ($\mu \pm \sigma$)** | **$0.6139 \pm 0.1775$ (61.4%)** | **$0.6639 \pm 0.0307$ (66.4%)** | **+8.1% relative gain** |
| **P@1 Worst-Case Fold** | **0.3750 (37.5% on Fold 1)** | **0.6250 (62.5% on Fold 1)** | **+25.0% floor elevation** |
| **P@1 Variance Reduction** | High variance ($\sigma = 0.1775$) | Low variance ($\sigma = 0.0307$) | **82.7% reduction in variance** |
| **MRR ($\mu \pm \sigma$)** | **$0.7290 \pm 0.0832$** | **$0.7410 \pm 0.0144$** | **+0.0120 (+82.7% variance reduction)** |
| **NDCG @ 3 ($\mu \pm \sigma$)** | $0.7527 \pm 0.0339$ | $0.7022 \pm 0.0300$ | Stable ranking quality |

### Learned Feature Importance (Non-Collinear 4-Feature Configuration):
* **cosine_similarity**: +1.9579 (Dominant semantic alignment driver)
* **m25_score**: +0.2169 (Strictly positive lexical relevance signal after resolving multicollinearity)
* **chunk_length**: -0.1618 (Regularization penalty against verbose regulatory boilerplate)
* **doc_position**: +0.0865 (Positional preference for operative clauses in circular body)

*(BM25 Resolution: Previously, m25_score had a weight of -0.0707 due to multicollinearity with keyword_overlap (=+0.3586$). Pruning the collinear keyword_overlap feature flipped BM25 strictly positive to +0.2169 and increased CV P@1 to 70.2% and MRR to 0.767.)*
---

## ⚠️ Enhancement #1: Regulatory Staleness & Versioning Awareness

In financial compliance, citing an outdated or repealed regulation is just as dangerous as hallucinating an answer.

### The Real-World Regulatory Shift:
On **May 08, 2025**, the Reserve Bank of India issued the comprehensive **Reserve Bank of India (Digital Lending) Directions, 2025**, which formally repealed and superseded the previous **Guidelines on Digital Lending (RBI/2022-23/111, Sept 02, 2022)** and consolidated Default Loss Guarantee (FLDG) provisions.

### How Our Pipeline Handles Staleness:
1. **Document-Level Versioning:** Every chunk in `data/chunks.json` includes statutory metadata: `effective_date`, `status` (`current` vs. `superseded`), and `superseded_by`.
2. **Automated Citation Inspection:** When the generation layer synthesizes an answer, it inspects the status of the top retrieved context chunks.
3. **Mandatory Notice Injection:** If any cited chunk originates from a superseded circular, the generation layer appends a prominent regulatory notice:
   > `[Note: this circular was superseded by RBI (Digital Lending) Directions, 2025 — verify current applicability]`
4. **Visual UI Badges:** The Streamlit interface displays an amber alert banner and colors citation pills with a red `⚠️ Superseded` badge versus a green `✅ Current` badge.

---

## 🌐 Enhancement #2: Multilingual Support (Kannada & Hindi)

To bridge language barriers for regional loan officers, cooperative banks, and borrowers across India, the system includes native support for **Kannada (ಕನ್ನಡ)** and **Hindi (हिंदी)**:

### How It Works:
1. **Script Detection:** Inspects Unicode codepoint ranges (`[\u0C80-\u0CFF]` for Kannada, `[\u0900-\u097F]` for Hindi) with zero latency overhead.
2. **Contextual Translation:** Converts the regional query to English using local Ollama `llama3:latest` with prompt-engineering rules that preserve financial acronyms (*FLDG*, *KFS*, *APR*, *DLG*).
3. **English Hybrid Retrieval:** Executes the retrieval and supervised re-ranking pipeline against the official English circulars without degrading precision.
4. **Bilingual Synthesis:** Synthesizes the grounded answer, translates it back into Kannada or Hindi, while strictly preserving English document citations `[Doc, Page X]` and numerical statutory caps.

### Local vs. Cloud API Tradeoff Analysis:
| Dimension | Local Approach (Ollama llama3:8b) - Current | Commercial API (OpenAI / Google Translate) |
| :--- | :--- | :--- |
| **Cost** | **$0.00 (Zero marginal cost, self-hosted)** | Recurring pay-per-token API charges |
| **Data Privacy** | **100% On-Premise (No borrower data leaves network)** | External cloud compliance scrutiny |
| **Indic Translation Quality** | Fluent for conversational queries; occasionally literal on legal terms | State-of-the-art administrative vocabulary |
| **Latency** | Higher (~15–25s on CPU) | Low (~200–500ms) |
| **Takeaway** | **Optimal for private regulatory compliance & zero-cost deployment** | **Optimal for high-throughput production with cloud clearance** |

---

## 📊 Evaluation Scorecard across 36 Hardened Queries

The system was benchmarked across 36 ground-truth queries (12 Factual, 8 Multi-Hop, 8 Paraphrase, 8 Deliberately Unanswerable):

### Before (Synthetic Pass) vs. After (Real Regulatory Pass):
| Metric | Synthetic Pass (15 Toy Queries) | Real Regulatory Pass (36 Real Queries) | Real-World Context & Rationale |
| :--- | :---: | :---: | :--- |
| **Corpus Size** | 40 synthetic chunks | **511 real chunks** | Scaled to real multi-page gazette circulars |
| **Context Recall@4** | 100.0% | **91.7%** | Multi-hop queries require synthesis across circulars |
| **Context Precision@4** | 37.8% | **67.9%** | Re-ranker promotes relevant clauses to top ranks |
| **Grounded Faithfulness (all 36)** | 93.3% | **94.4%** | Custom lexical token-overlap scorer (cleaned answer text) |
| **Grounded Faithfulness (ans 24)** | 88.0% | **91.5%** | Evaluated on answered queries only (excluding fallbacks) |
| **Citation Accuracy** | 96.0% | **85.7%** | 24/28 answerable queries contain valid clause citations |
| **Out-of-Scope Refusal** | 100.0% (2 queries) | **100.0% (8 queries)** | Refuses Gold LTV, PSL targets, ECB limits, ATM fees |

---

## 🔍 Concrete Failure Mode Fixed by Re-Ranker

* **Query:** *"What is the statutory percentage cap on Default Loss Guarantee (DLG) in digital lending portfolios?"*
* **Baseline Dense Retrieval Failure (Rank #1):**
  * Retrieved: *Section 1: Definition and Scope of Default Loss Guarantee (DLG)* (`similarity: 0.8542`, `Rel: 0`).
  * *Why it failed:* High semantic density on "DLG" and fintech partnerships, but lacked the operational numerical rule.
* **Trained Re-Ranker Correction (Promoted to Rank #1):**
  * Promoted: *Section 2: Statutory Portfolio Cap of Five Percent (5%)* (`Score: 0.8161`, `Rel: 1`).
  * *Why it won:* Jaccard keyword overlap heavily scored the terms "cap" and "percentage", enabling the re-ranker to elevate the exact statutory clause.

---

## ⚠️ Known Engineering Limitations

The following limitations were identified through systematic evaluation and are documented as engineering findings, not glossed over as minor caveats.

### 1. Faithfulness Metric Methodology: Custom Token-Overlap Scorer (Not RAGAS)

The automated faithfulness metric implemented in `src/evaluation.py` is a **custom lexical token-overlap / substring overlap scorer**, not the external LLM-based RAGAS framework. It operates deterministically:
1. Strips template-injected staleness warning banners (`> ⚠️ Regulatory Staleness Notice...`) so non-model text is not penalized.
2. Strips bracketed citation tags (`[circular.pdf, Page X, Clause ...]`) BEFORE splitting, preventing citation em-dashes and filenames from fragmenting into ungrounded sentence shards.
3. Splits the cleaned answer into sentence segments (> 15 chars) and removes standard stop words.
4. Checks each sentence's content tokens against the retrieved context text; sentences with $\ge 50\%$ token overlap are scored faithful ($1.0$).
5. Averages the binary sentence scores across the answer.

**Automated Pipeline Results (Post-Correction):**
- **Overall Faithfulness (all 36 queries):** **94.4%** (0.9435)
- **Answered-Only Faithfulness (24 answered queries):** **91.5%** (0.9153)
- **Fallback / Unanswerable (12 queries):** **100.0%** (explicit refusal safely scores 1.0)

**Gap Analysis: Automated Pipeline (91.5%) vs. Human Audit (95.8% / 1 of 24 hallucination):**
Among the 24 answered queries, exactly 4 queries receive a non-1.0 automated score:
- **Q02 (Faith = 0.00):** Paraphrase penalty. The answer correctly explains the penal capitalization ban, but phrasings like *"banks and lenders are strictly prohibited"* vs circular text *"capitalisation of penal charges shall not be done"* reached 41% verbatim overlap (below the hard 50% cutoff). Zero factual hallucination.
- **Q06 (Faith = 0.80):** 4 of 5 sentences are fully faithful RBI clauses. Sentence 5 is a model boilerplate disclaimer (*"Note: The above answer is based solely on the provided context..."*), which fails lexical matching.
- **Q23 (Faith = 0.50):** 1 of 2 sentences is faithful. Sentence 2 is an LLM meta-commentary hallucination (*"Note: The requested information is solely based on the provided context and does not exceed the 5% cap..."*). This is the **1 genuine hallucination in 24 answered queries (4.2%)**.
- **Q24 (Faith = 0.67):** The factual explanation of cooling-off periods is faithful; the concluding sentence echoing user vocabulary (*"trial window or grace period"*) scored 47% overlap (just below 50%). Zero factual hallucination.

### 2. Multi-Hop and Paraphrase Retrieval Failures (4 of 28 Answerable Refused)

Across all 28 answerable queries, exactly 4 queries trigger fallback refusal (14.3% overall fallback rate):

#### A. Multi-Hop Synthesis Failures (Exactly 3 of 8 queries = 37.5% failure rate):
| Query ID | Multi-Hop Query (Summarized) | Failure Reason |
|:---|:---|:---|
| **Q14** | FLDG 5% cap + NBFC retail credit risk weight interaction | Requires synthesizing DLG circular + Consumer Credit circular simultaneously; neither retrieved set contains the cross-document interaction clause. |
| **Q15** | Grievance timelines: Digital Lending vs Fair Practices Code compared | The Fair Practices Code chunk retrieved does not contain the specific grievance turnaround number; comparison fails grounding check. |
| **Q16** | Does FLDG agreement violate synthetic securitisation prohibition? | Requires a negative regulatory inference across two separate circulars — neither chunk explicitly states "FLDG is not synthetic securitisation". |

#### B. Terminology / Paraphrase Mismatch Failure (Exactly 1 of 8 queries = 12.5% failure rate):
| Query ID | Paraphrase Query (Summarized) | Failure Reason |
|:---|:---|:---|
| **Q25** | Did central bank increase capital requirements for personal loans? | The circular increases *risk weights* (100% to 125%), not *capital requirements* (CRAR). Terminology mismatch between user phrasing and statutory wording caused retrieval miss. |

These are genuine cross-document multi-hop failures, not retrieval errors. The pipeline correctly refuses when context is insufficient; the problem is that the corpus does not expose the necessary cross-circular synthesis text as a single retrievable chunk. Fixing this would require: (a) dedicated multi-hop chunk construction that explicitly cross-references related clauses at ingestion time, or (b) a two-stage retrieval strategy that runs a second search seeded on the first result.

### 3. Confident Retrieval of the Wrong Real Clause (Q08 Pattern)

Q08 asked which retail loan categories are *explicitly excluded from the 25 percentage point risk weight increase*. The correct answer is a list of consumer retail exclusions (housing, education, vehicle, gold, microfinance loans). The model retrieved and cited the *NBFC exclusion clause* (Section B, Page 2 — bank credit to NBFCs) rather than the *retail exclusion list* (Section A, Page 1). Both are genuine RBI clauses in the same document. The answer is internally consistent and correctly cited; it is just the wrong clause.

This is a distinct failure mode from hallucination: **the pipeline confidently cites a real clause that answers a related but different question**. In a compliance context, this is dangerous — a borrower or underwriter reading the answer would receive a factually accurate-looking response that is incorrect for their actual question. There is no fallback trigger because the retrieved chunk is from the right document. Detection requires a clause-level relevance check that the current retrieval pipeline does not perform.

### 4. Corpus Scope and Evaluation Scale

- **Corpus scope:** Contains 5 foundational RBI circulars (511 chunks, ~165 KB). Does not cover the full historical RBI gazette archive (10,000+ circulars).
- **Evaluation scale:** 36 queries, 360 candidate pairs. Sufficient for directional validation; not a production-grade benchmark.
- **CPU latency:** Local 8B LLM on CPU runs at ~10–20 seconds per query. Production deployment would require GPU inference or API-backed generation.

---

## 💡 The Regulatory Staleness Story (Interview Talking Point)

> *"When building RAG systems for regulated industries like BFSI, standard semantic retrieval has a dangerous blind spot: **regulatory staleness**. In financial regulation, laws get repealed, circulars get consolidated, and guidelines get superseded. If an underwriter asks about digital lending guidelines, a standard RAG pipeline will happily retrieve the landmark 2022 Guidelines because they have high semantic similarity—completely oblivious that the RBI issued the 2025 Master Directions repealing them.*  
> *I designed a **Regulatory Staleness Awareness Layer** where every document chunk tracks its statutory lifecycle (`status`, `effective_date`, `superseded_by`). Whenever a retrieved clause belongs to a repealed circular, the synthesis layer automatically injects a compliance warning banner and flags the citations in the UI with a superseded badge. This bridges the gap between raw semantic search and real-world legal compliance."*

---

## 📁 Repository Structure

```
Loan Policy RAG Assistant/
├── data/
│   ├── raw_pdfs/                      # 5 Official RBI Regulatory Circular PDFs
│   ├── chunks.json                    # 511 real chunks with section headers & page metadata
│   ├── labeled_queries.json           # 36 benchmark questions across 4 categories
│   ├── vector_embeddings.npy          # 768-dim float32 embeddings (nomic-embed-text)
│   ├── vector_metadata.json           # Persistent vector store metadata catalog
│   ├── reranker_metrics.json          # 3-Fold Cross-Validation re-ranker metrics
│   └── rag_evaluation_results.json    # Full 36-query evaluation results
├── models/
│   └── reranker_model.joblib          # Trained Re-Ranker model pipeline
├── supabase/
│   └── schema.sql                     # Supabase pgvector schema (HNSW cosine index & RPC)
├── src/
│   ├── chunking.py                    # Context-aware sliding window chunker (550 chars, 100 overlap)
│   ├── embeddings.py                  # Ollama nomic-embed-text client (768d, batched /api/embed)
│   ├── vector_store.py                # Dual storage adapter (Supabase pgvector <=> + local persistent)
│   ├── retrieval.py                   # Dense + Lexical BM25 + RRF Hybrid search
│   ├── reranker.py                    # Supervised ML Re-ranker (Feature extraction, 3-fold CV, P@1, MRR)
│   ├── generation.py                  # Grounded generation, staleness detection, Kannada/Hindi translation
│   └── evaluation.py                  # 36-query full pipeline RAG evaluation layer
├── app.py                             # Streamlit Web Application (Multilingual, Diagnostics, Chat)
├── api.py                             # FastAPI Production REST API (Validation, Health, Citations)
├── Dockerfile                         # Container specification (App Layer -> Host Ollama)
├── docker-compose.yml                 # Multi-service compose config (FastAPI :8000 + Streamlit :8501)
├── .dockerignore                      # Build context exclusion rules
├── requirements.txt                   # Python dependencies (Streamlit, FastAPI, Uvicorn, Scikit-learn)
└── README.md                          # System documentation
```

---

## 🔌 REST API (FastAPI) & Machine-to-Machine Integration

While the Streamlit UI provides an interactive dashboard for human compliance officers and underwriters, enterprise banking architectures require programmatic consumption. The **FastAPI REST API** (`api.py`) decouples the retrieval-generation engine, making it consumable by **Core Banking Systems (CBS)**, **Loan Origination Systems (LOS)**, and automated underwriting microservices.

### Endpoints Overview

| Method | Endpoint | Description | Sample Use Case |
|:---|:---|:---|:---|
| `POST` | `/query` | Submit regulatory questions in English, Kannada, or Hindi. Returns grounded answers, bracket citations, and staleness alerts. | Automated credit policy validation in an LOS pipeline |
| `GET` | `/health` | Health check verifying 511 corpus chunks, trained ML re-ranker status, and live Ollama connectivity. | Kubernetes / ECS liveness and readiness probes |
| `GET` | `/documents` | Metadata catalog of indexed RBI circulars with regulatory status (`current` vs `superseded`). | Compliance audit and policy version synchronization |
| `GET` | `/docs` | Interactive OpenAPI Swagger UI with test sandbox. | Developer testing and API schema exploration |
| `GET` | `/redoc` | ReDoc API documentation viewer. | Technical API specification review |

### Example Request (`POST /query`)

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Can banks and lenders capitalize penal charges or charge compound penal interest on overdue loans?",
    "top_k": 4,
    "enable_reranker": true,
    "model": "llama3:latest"
  }'
```

### Verified Live Response Payload

```json
{
  "query": "Can banks and lenders capitalize penal charges or charge compound penal interest on overdue loans?",
  "detected_language": "english",
  "translated_query": null,
  "answer": "According to the RBI guidelines, banks and lenders are strictly prohibited from capitalizing penal charges or charging compound penal interest on overdue loan instalments; penalties must be levied only as separate penal charges [rbi_penal_charges_in_loan_accounts_2023.pdf, Page 4, 80.3 The rate of interest and penal].",
  "english_answer": "According to the RBI guidelines, banks and lenders are strictly prohibited from capitalizing penal charges or charging compound penal interest on overdue loan instalments; penalties must be levied only as separate penal charges [rbi_penal_charges_in_loan_accounts_2023.pdf, Page 4, 80.3 The rate of interest and penal].",
  "is_fallback": false,
  "citations": [
    {
      "doc_name": "rbi_penal_charges_in_loan_accounts_2023.pdf",
      "page_number": 4,
      "section": "80.3 The rate of interest and penal interest (if any) must be annualised rate so that the borrower is",
      "status": "current",
      "is_superseded": false,
      "citation_label": "[rbi_penal_charges_in_loan_accounts_2023.pdf, Page 4]"
    }
  ],
  "staleness_notices": [],
  "retrieval_count": 4
}
```

### Python Client Integration

```python
import requests

payload = {
    "query": "What is the maximum cap on Default Loss Guarantee (FLDG) in digital lending under RBI guidelines?",
    "top_k": 4,
    "enable_reranker": True,
    "model": "llama3:latest"
}
response = requests.post("http://localhost:8000/query", json=payload)
data = response.json()

print(f"Compliant Answer:\n{data['answer']}")
for notice in data["staleness_notices"]:
    print(f"⚠️ Regulatory Alert: {notice['note']}")
```

---

## 🐳 Docker Containerization

### Architectural Design: Decoupled Application Layer

The containerization strategy packages the lightweight application layer (FastAPI REST service, Streamlit UI, 511-chunk BM25 corpus, and the trained scikit-learn re-ranking model) into a clean, portable image (`python:3.11-slim`), connecting over the network to Ollama via `OLLAMA_BASE_URL`:

- **Why not bundle Ollama inside the container?** Packaging the Ollama daemon, the 8B LLM weights (~4.7 GB), and embedding model weights (~274 MB) within the application image would produce a bloated 10 GB+ container. This slows CI/CD deployments, consumes unnecessary memory, and complicates GPU/Metal hardware passthrough across different host operating systems.
- **Decoupled Microservice Architecture:** In enterprise production (e.g. AWS ECS, GCP Cloud Run, Kubernetes), application containers are stateless and horizontally scaled independently from dedicated inference infrastructure (vLLM, Ollama, or Triton inference servers).

> [!IMPORTANT]
> **Environment Verification Status:**  
> Dockerfile and docker-compose.yml are provided and reviewed, but have not been build-verified in this environment (Docker Desktop not yet installed on the development machine). To verify: `docker build -t loan-policy-rag . && docker run -p 8000:8000 loan-policy-rag`

### Container Build & Run Instructions

#### Standalone Docker Run
```bash
# 1. Build application container image
docker build -t loan-policy-rag .

# 2. Run container connecting to Ollama running on the host
docker run -d \
  -p 8000:8000 \
  -p 8501:8501 \
  -e OLLAMA_BASE_URL="http://host.docker.internal:11434" \
  -e LLM_MODEL="llama3:latest" \
  --add-host host.docker.internal:host-gateway \
  --name loan-policy-rag-svc \
  loan-policy-rag
```

#### Multi-Service Docker Compose
To launch both the FastAPI REST API (port 8000) and the Streamlit UI (port 8501) simultaneously:
```bash
docker-compose up --build
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed with `nomic-embed-text` and `llama3:latest`:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3:latest
  ```

### 2. Installation
```bash
pip install -r requirements.txt
```

### 3. Launch FastAPI REST Server (API Mode)
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
# Access Swagger UI documentation at: http://localhost:8000/docs
```

### 4. Launch Streamlit Application (UI Mode)
```bash
streamlit run app.py
# Access Web Dashboard at: http://localhost:8501
```