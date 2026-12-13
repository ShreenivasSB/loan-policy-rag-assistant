# Implementation status

Continuation audit, 8 December 2026. Baseline test run passed 7 tests with one LangChain deprecation warning. This tracker records verification evidence, including outstanding work.

| Master requirement | Status | Evidence and remaining work |
| --- | --- | --- |
| Repository audit and feature branch | Partially implemented | feature/agentic-rag exists. Source and diff inspected. Corpus provenance and full dependency audit outstanding. |
| Baseline preservation | Implemented and verified | API contract and startup checks pass. Streamlit still selects Baseline RAG by default. The completed V1 run records two baseline errors. |
| Planning, routing, decomposition | Partially implemented | Conditional routing, compound-subject regression and multilingual routing tests pass. Complex decomposition remains rule-based. |
| Hybrid retrieval and re-ranker reuse | Implemented and verified | Live paired-run artifacts contain local corpus retrieval and re-ranker output. Supabase integration has not been exercised. |
| Six typed research tools | Partially implemented | Inputs validated. Output contracts, filtering and timeouts need work. |
| Evidence relevance and contradiction checks | Partially implemented | Structured verifier, malformed-output and conflict tests pass. The V2 diagnostic still shows a passage failure on Q08 and insufficient evidence on Q14. |
| Numerical claims and citation alignment | Implemented and verified | Controlled tests exercise incorrect amounts, units, pages, clauses and unsupported claims. Live citation accuracy is measured separately. |
| Regulatory date and supersession checks | Partially implemented | Effective-date and supersession fixtures pass. Q01 and Q04 demonstrate the consequence of missing successor text. |
| Bounded corrective retrieval | Implemented and verified | Execution test confirms three research rounds and two retries. Rewrite quality remains limited. |
| SQLite persistence and human review | Implemented and verified | SQLite reopen, approve, reject, research-more, duplicate IDs, review authorization and workflow separation pass controlled tests. Concurrent review across separate processes is outside verified scope. |
| Local model structured outputs | Implemented and verified | Llama 3 returned schema-valid output during a live probe. Malformed results and unknown IDs fail closed in tests. |
| Injection defense, secrets and isolation | Partially implemented | Fixture tests cover instruction separation, reviewer authorization and distinct workflow state. The status endpoint relies on workflow ID possession. It lacks per-user authorization. |
| Observability | Partially implemented | Node sequences, tool timing/error events, retries and review state are recorded. The in-flight benchmark does not capture comparable token counts. |
| FastAPI integration | Implemented and verified | API tests exercise OpenAPI route compatibility, response shape, validation, review authentication and missing state. |
| Streamlit integration | Partially implemented | Startup smoke and mode-selector check pass. The full interactive flow and paired dashboard are unverified. |
| Original 36-question evaluation | Run complete, partial adjudication | All 72 mode records and original aggregate files are preserved. Two baseline cases record runtime errors. Nine paired cases have manual correctness scores. |
| Held-out evaluation | Partially implemented | All 20 fixture cases passed. Targeted Ollama probes exercise conflict detection, injection, missing evidence and translation. |
| Q08/Q14/Q15/Q16/Q25 investigation | Verified V1 traces, focused V2 diagnostics | Q08 and Q14 remain unresolved in V2. Q16 historical retrieval and answer recovered in both V2 corpora. Q15 and Q25 were not included in the V2 diagnostic. |
| Automated testing | Implemented and verified | 69 tests passed, including the controlled held-out suite, resume and isolation tests, and independent V2 regressions. |
| Docker and local deployment | Blocked for Docker | Docker is absent. Local startup passed. Compose health checks and checkpoint volume are configured. |
| CI and dependency compatibility | Partially implemented | Local checks and dependency resolution passed. CI now checks the existing corpus without regenerating it. Hosted CI has not run on this branch. |
| README, API and evaluation documentation | Implemented | Repository docs describe actual behavior and reproduction steps. Results are updated as live cases are adjudicated. |
| Interview guide and resume bullets | Implemented | Guide distinguishes verified functionality from measured evaluation and remaining limitations. |
| V2 comparison and acceptance | Diagnostic complete | Five configurations compared. Historical recovery and reduced retrieval rounds measured. Two answerable refusals in three cases leave baseline as the default. No full V2 run launched. |

## Continuation verification

- 69 tests passed, including 20 held-out scenarios using controlled fixtures and V2 regressions for scope, numerical units, historical applicability and retrieval termination.
- Local llama3 returned a schema-valid evidence judgment in a live capability probe, reporting 158 tokens. This verifies the structured-output interface on one input.
- Saved re-ranker metadata identified scikit-learn 1.8.0. The project dependency now matches that version.
- API tests require local socket-pair support on Windows. They passed outside the restricted sandbox.
- The completed V1 run is `data/evaluations/20261208T135350Z`. Use `src.evaluation_report` for counts and partial manual adjudication. The expanded corpus is separately versioned under `data/expanded_v2`.
- All 20 held-out fixture scenarios passed. Five targeted live probes recorded three successful behaviors, one inconsistent conflict judgment, and one translation timeout.
- Streamlit startup and the baseline FastAPI response contract passed their smoke checks.
- No Docker executable was found on PATH. Docker build verification remains blocked by its absence.
- CI no longer regenerates synthetic PDFs over the regulatory corpus.

The original definition of done is not satisfied.
