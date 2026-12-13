# Loan Policy RAG Assistant

A local retrieval-augmented generation (RAG) portfolio project for exploring indexed RBI lending circulars. It uses Ollama, a trained logistic-regression re-ranker, Streamlit, and FastAPI. The original indexed corpus contains 511 chunks. The optional, separately versioned V2 index contains 709 chunks, including 198 from six pinned RBI successor PDFs.

## How the modes differ

| Mode | Workflow | Exposure |
| --- | --- | --- |
| **Baseline RAG** | Dense retrieval plus BM25, followed by optional supervised re-ranking and grounded generation. Returns source references and flags superseded material using corpus metadata. | **Default** in Streamlit. Available through `POST /query`. |
| **Agentic V1** | LangGraph classifies the question, retrieves candidates with typed tools, checks eligibility and evidence, and can retry twice before synthesis and claim validation. SQLite checkpoints preserve workflow state, and authorized reviewers can resume paused cases. | Select **Agentic RAG** in Streamlit or call `POST /agentic/query` with `AGENT_WORKFLOW_VERSION=v1`, the default agentic version. |
| **Agentic V2 — experimental** | The fast path uses eligible candidates and one extractive model call, then checks passage boundaries, numbers, citations, and applicability. The complex path can split topics, perform semantic evidence checks, try one corrective round, or pause for review. V2 tracks historical intent separately from complexity and avoids retrying unchanged candidate sets. | Opt in with `AGENT_WORKFLOW_VERSION=v2`. Use `AGENT_CORPUS_DIR=data/expanded_v2` to select the expanded index and a separate SQLite checkpoint file. |

Baseline and V1 support English, Kannada, and Hindi through script detection and local translation. V2 can translate incoming queries but returns English source extracts. The tool allowlist is limited to the indexed corpus; there is no live regulatory lookup in the workflow. The expanded index covers selected commercial-bank and NBFC material, and the original corpus preserves historical metadata for reproducibility.

## Evaluation evidence

- **Completed V1 benchmark** — 36 questions and 72 mode records on the original corpus. V1 completed all 36 workflows. Baseline completed 34 and recorded two runtime errors. Both refused **8/8** unanswerable cases. V1 refused **26/28** answerable cases, compared with **4/26** completed answerable baseline cases. Only the first nine pairs have manual correctness and citation scores. [Run records](data/evaluations/20261208T135350Z/results.json) · [Manual adjudication](data/evaluations/20261208T135350Z/adjudication.json)
- **Four-question V2 diagnostic** — five configurations on three answerable questions and one out-of-scope question. Each V2 configuration answered **1/3** answerable questions correctly and refused the out-of-scope case. On this subset, V2 averaged **1.00 retrieval round**, compared with **2.25** for saved V1. No full V2 benchmark was run. [Diagnostic records](data/evaluations/20261208T172547Z-v2-diagnostic/results.json) · [Acceptance report](docs/ACCEPTANCE_REPORT.md)

The earlier baseline and re-ranker artifacts remain available for historical comparison. See [baseline evaluation](data/rag_evaluation_results.json), [re-ranker metrics](data/reranker_metrics.json), and the [evaluation guide](docs/EVALUATION.md) for how to interpret them.

## Known limitations and future work

- **Q08 — exact passage rejection.** V2 retrieved the correct clause but rejected the generated passage in both diagnostic configurations. The exact source sentence passes the validator on direct replay. The rejected model text was not retained.
- **Q14 — entity-specific retrieval.** The follow-up split the question into distinct searches, but the applicable NBFC risk-weight row was indexed and missed. Preliminary verification still reported sufficient evidence, and synthesis refused. [Q14 follow-up](data/evaluations/20261208T173732Z-v2-diagnostic/Q14_agentic_v2_expanded.json)
- Future work includes selecting exact source spans without requiring the model to reproduce them, retaining entity constraints across subqueries, and checking sufficiency separately for each requested topic. The diagnostic evidence does not support a change to the default mode.

## Windows demo

Run from the repository root with Python 3.12 and [Ollama](https://ollama.com/) installed. Start the Ollama service first if it is not running.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3:latest
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501). **Baseline RAG** is initially selected. Choose **Agentic RAG** to demonstrate V1. For the API, run `.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000` and open [Swagger UI](http://127.0.0.1:8000/docs).

For the experimental expanded-corpus V2 demo, stop the prior UI and start a new one in the same terminal after setting these values:

```powershell
$env:AGENT_WORKFLOW_VERSION = 'v2'
$env:AGENT_CORPUS_DIR = 'data/expanded_v2'
$env:AGENT_CHECKPOINT_PATH = 'data/agentic_v2.sqlite'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Select **Agentic RAG** and try the historical question from Q16: “Does an FLDG agreement complying with the 2023 DLG circular violate the synthetic securitisation prohibition mentioned in the 2022 Digital Lending Guidelines?” The saved diagnostic shows a supported historical extract; live model output can vary. See the [setup guide](docs/LOCAL_SETUP.md) for reviewer-token setup and API examples.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.evaluation_report data/evaluations/20261208T135350Z
```

[Interview guide](docs/INTERVIEW_GUIDE.md) · [Source inventory and checksums](docs/rbi_successor_sources.json) · [Expanded corpus manifest](data/expanded_v2/manifest.json)
