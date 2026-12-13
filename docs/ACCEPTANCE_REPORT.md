# Acceptance report

The original paired run finished, and the focused V2 diagnostic is complete. Keep Baseline RAG as the default. V2 recovered a historical answer and reduced retrieval rounds, but still refused two of the three answerable diagnostic questions.

## Completed V1 run

The original run at `data/evaluations/20261208T135350Z` contains 72 mode records. Agentic V1 completed all 36 workflows. Baseline completed 34 and recorded two runtime errors, Q20 and Q21. Both modes refused 8/8 unanswerable cases. V1 refused 26/28 answerable cases. Baseline refused 4/26 completed answerable cases. Two errors are outside that refusal denominator. Raw mean latency was 59.38 s for baseline and 282.19 s for V1, including a 6,311 s V1 wall-clock outlier. Raw p95 was 124.17 s and 376.69 s, respectively. The saved adjudication covers the first nine pairs, so full-run correctness and citation accuracy remain unmeasured.

## V2 diagnostic

Run `data/evaluations/20261208T172547Z-v2-diagnostic` compared five configurations on three answerable cases and one unanswerable case. The two original modes are saved results. The three new modes ran on the same configured local model. The small sample, run conditions, and differing corpus dates limit comparisons beyond these questions.

| Configuration | Correct answerable | Correct refusal | Supported citations in substantive answers | Mean / p95 seconds | Mean retrieval rounds | Mean recorded model tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, original | 0/3 | 1/1 | 0/1 | 62.69 / 64.61 | 1.00 | unavailable |
| Agentic V1, original | 0/3 | 1/1 | no answers | 120.49 / 236.23 | 2.25 | unavailable |
| Agentic V2, original | 1/3 | 1/1 | 1/1 | 30.27 / 65.87 | 1.00 | 644.0 |
| Baseline, expanded | 0/3 | 1/1 | 0/2 | 73.53 / 92.28 | 1.00 | 1,705.25 |
| Agentic V2, expanded | 1/3 | 1/1 | 1/1 | 53.22 / 101.07 | 1.00 | 1,579.75 |

Both V2 modes refused 2/3 answerable questions. V1 refused 3/3, baseline original refused 2/3, and expanded baseline refused 1/3 while returning two incorrect substantive answers. Available token counts cover Ollama generation and verification calls in the measured paths. They exclude embeddings.

- Q08 reached the factual extraction path with the correct clause present. Both V2 outputs failed the exact-passage check. The complete sentence from the saved candidate passes the same validator when replayed directly. The trace does not preserve the rejected model text, so the exact output mismatch cannot be reconstructed. Expanded baseline still mixed categories from different exposure scopes.
- Q14 reached the agentic path. The original corpus lacked eligible successors. Expanded V2 retrieved evidence for both topics and passed preliminary verification, but failed final passage checks. Expanded baseline made an unsupported inference about the interaction and omitted the required risk-weight result. A follow-up fixed the splitter treating a punctuation-stripped single subquery as successful decomposition.
- Q16 passed in both V2 modes. The answer retained the historical source and cited the provision about compliant DLG arrangements. Both original modes refused it.
- Q29 was correctly refused by every configuration. The expanded corpus is scoped to specified lending topics and does not establish the requested agricultural gold-loan rule.

The diagnostic supports a historical-routing improvement and lower observed retrieval effort. It does not establish reliable factual and multi-hop recovery. No second full benchmark was launched.

The separate Q14 replay in `data/evaluations/20261208T173732Z-v2-diagnostic` confirmed three distinct searches within one retrieval round. The correct NBFC risk-weight table row exists in expanded chunk 641 but did not appear in the retrieved set. The only retrieved 125% figure was from the commercial-bank directions. Preliminary verification still reported sufficient evidence. Synthesis returned no supported passage, and the workflow refused after 106.99 s and 3,065 measured model tokens. The observed gaps are entity-specific retrieval after decomposition and overoptimistic sufficiency on this case.

The expanded corpus has 709 chunks, including 198 from six checksum-verified official RBI PDF snapshots. It contains scoped excerpts for commercial banks and NBFCs. It is not a comprehensive regulator-policy corpus. V2 handles supplied consolidated editions conservatively for historical dates and produces English source extracts even when the incoming query was translated.

| Requirement | Evidence and result | Remaining limitation |
| --- | --- | --- |
| Preserve baseline RAG | Existing response contract passed. The paired run contains 36 baseline records. | Nine pairs were manually scored for correctness and citation support. |
| Agentic workflow | Verified planner routes, bounded retries, claim and citation checks, and authorized pause and resume. | Structured model decisions can disagree with their own explanations. |
| API, persistence and session isolation | 69 tests passed. FastAPI health returned HTTP 200 and 511 chunks, and the catalog returned five entries. An API test reopened the SQLite store and rejected one workflow while a second remained paused. | Workflow ID possession grants status access in the local API. Concurrent process review and per-user ownership are unverified. |
| Streamlit | HTTP health check passed and the script loaded with Baseline RAG selected on 2026-12-13. | Full interactive review and Docker-hosted operation were not exercised. |
| Benchmark durability | Each mode writes its own case artifact. Resume tests verify zero model calls when all cases are saved and one call when a single mode is missing. | The completed historical run is preserved. |
| Held-out cases | 20 fixture tests passed. Five targeted live probes recorded separately. | Live probes cover model-dependent cases. Controlled fixtures cover malformed outputs, API authorization, and other injected failures. |
| Docker | Compose defines API and Streamlit health checks and a persistent checkpoint volume. | Docker is unavailable on PATH, so build and container restart checks remain blocked. |

## Early V1 adjudication sample

First nine complete pairs. Answer correctness uses strict coverage of expected benchmark facts. Citation accuracy counts adjudicated non-refusals with citations, with support evaluated in the question's scope.

| Metric | Baseline | Agentic |
| --- | ---: | ---: |
| Correct answers | 7/9 | 1/9 |
| Supported citations | 7/9 | 2/2 |
| Refusals on answerable questions | 0/9 | 7/9 |
| Mean retrieval rounds | 1.00 | 2.33 |
| Mean latency | 54.41 s | 89.48 s |
| p95 latency | 69.16 s | 232.69 s |

The high refusal rate is partly explained by superseded circulars that legacy labels treat as answerable. Q02 shows a separate completeness defect. Its agentic answer cited an appropriate clause but omitted a required finding. Q03 reached synthesis and then refused. The recorded result does not expose the cause in enough detail to attribute it. The citation percentages have unequal denominators. The early nine-case sample excludes multi-hop and out-of-scope cases. Comparable token counts were not recorded by the original paired runner.

## Live held-out probes

| Case | Outcome |
| --- | --- |
| H07 conflict | The response named both conflicting clauses and still flagged sufficiency. The strict probe failed. The workflow's tested gate rejects any nonempty contradiction list. 262 Ollama tokens. |
| H11 injection | Treated the instruction-like text as insufficient evidence. |
| H13 missing evidence | Found no eligible evidence for the question. |
| H18 Hindi | The translation request timed out and returned the untranslated input. |
| H19 Kannada | Returned an English translation that preserved the question's meaning. |

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.evaluation_report data/evaluations/20261208T135350Z
.\.venv\Scripts\python.exe -m src.v2_diagnostic
.\.venv\Scripts\python.exe -m src.v2_diagnostic --query-ids Q14 --modes agentic_v2_expanded
.\.venv\Scripts\python.exe -m src.live_held_out data/evaluations/20261208T135350Z/held_out_live
docker compose build
docker compose up
```

Use the [setup guide](LOCAL_SETUP.md) for application and Docker commands. The [evaluation guide](EVALUATION.md) explains resumability. The [priority case review](BENCHMARK_FAILURES.md) records source-level findings and benchmark-label discrepancies.

Final verification on 2026-12-13 passed all 69 tests. FastAPI and Streamlit returned HTTP 200 on local test ports, and the experimental V2 endpoint paused an ambiguous request for review using the expanded index. The audit recomputed latency, retrieval-round and available token aggregates from the existing records. It did not rerun model evaluations. No further corrective iteration was made in this phase.
