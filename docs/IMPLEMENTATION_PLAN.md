# Agentic RAG implementation plan and audit

## Audit (2026-12-08)

The baseline has 511 indexed chunks from five RBI PDFs, local persisted embeddings, BM25 retrieval, hybrid rank fusion, a persisted logistic-regression re-ranker, version metadata, FastAPI, Streamlit, Docker configuration, and a 36-query historical evaluation artifact. These are implemented in `src/`, not merely documented.

Gaps found: no LangGraph state machine, no typed agent tools, no persistent workflow or human review, no agentic API/UI path, no automated CI, and no pytest suite. The current evaluation's faithfulness measure is lexical rather than factual adjudication. The Supabase schema also has a destructive `DROP TABLE` intended for a rebuild and must not be run against an existing environment.

## Delivery phases

1. Preserve `/query` and add LangGraph state, typed local-corpus tools, bounded retrieval correction, validation, SQLite checkpoints, and human-review interrupts.
2. Add additive FastAPI and Streamlit Agentic RAG paths with structured traces.
3. Add deterministic mocked tests, held-out adversarial scenarios, CI, environment template, and documentation that reports only actual measurements.

## Architectural decision

Routing and basic evidence checks are deterministic Python operations, avoiding unnecessary LLM calls. The existing generator remains the only synthesis call. The workflow uses only local, allow-listed corpus tools; it has no shell, arbitrary SQL, or internet tool.

## V2 correction plan

### Sequence and provenance

1. Let the original V1 paired run in `data/evaluations/20261208T135350Z` finish. Confirm all expected mode records and the aggregate output. Preserve its configuration, input corpus, and evaluation artifacts. If the writer exits prematurely, audit the records and resume missing cases on the V1 configuration.
2. Validate the RBI source inventory against the original notifications, repeal provisions, the November 2025 withdrawal notice and its register. The May 2025 directions are an intermediate historical instrument. For each of the six successor documents, verify the exact official PDF, document number and edition, regulated entity scope, commencement, amendments or clause-specific dates, and any applicable withdrawal. Record the RBI URL and SHA-256 of the retained bytes. Unknown dates or unclear scope block ingestion of the affected provisions.
3. Build a separately named expanded corpus and index after the V1 evaluation finishes. Preserve the original byte-for-byte. Pin the corpus, source and model identifiers in each evaluation run. Search the applicable successor before refusing a current query when a predecessor is out of force.

### Routing and validation

Resolve question complexity independently of regulatory time. A single question can be both historical and multi-topic. Route straightforward facts through hybrid retrieval, one grounded synthesis pass, and citation, amount, applicability and claim-support checks. Use decomposition, semantic verification and bounded corrective retrieval for complex, cross-topic, comparative or conflicting questions. Resolve explicit historical instruments and dates using the verified applicability interval. Use current scope for explicit current questions. Clarify or review ambiguous temporal or entity scope when it materially changes the answer.

Record insufficient evidence, irrelevant evidence, verifier uncertainty and execution errors separately. A failed semantic judgment alone cannot establish that evidence is missing. Use exact citation and conservative deterministic checks where they establish support. Keep unresolved claims out of the answer and escalate where warranted. Deduplicate rewritten queries, stop when the eligible candidate set is unchanged, and retain the retry cap. Enforce Pydantic consistency for contradictions and sufficiency. Normalize durations and currency denominations without conflating percentage points with percentages. Retain clause-level number and claim alignment.

### Independent regression gates

| Observed failure | Independent test |
| --- | --- |
| Q08 verifier false negative | Use a different domain fixture where a direct clause appears below related distractors. Simulate a semantic omission and a verifier execution failure. A supported, precisely cited claim remains available, and a scope-mismatched claim remains blocked. |
| Q14 routed as factual | Use an unseen question joining two regulatory topics without a simple conjunction pattern. Assert cross-topic routing and retrieval of both evidence needs. |
| Q16 lost historical evidence | Use different dated instruments and an explicit historical question. Assert that the historically applicable clause survives filtering and cannot be reused as current authority. |

Cover current, historical and ambiguous time intents, including comparison across versions. Keep benchmark IDs, wording and expected answers out of production logic.

After V1 exits, implement these corrections in the existing graph, tools and validators. Run a small diagnostic comparison before any full benchmark, separating the original and expanded corpus effects across the five requested configurations. Continue with independent held-out checks. Record measured correctness, citation support, refusals, multi-hop results, latency, retrieval rounds and available token counts. Preserve Baseline RAG as the default until the results justify a change.
