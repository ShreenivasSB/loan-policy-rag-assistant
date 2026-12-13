# Interview guide: Agentic Loan Compliance & Regulatory Intelligence

## 30-second introduction

I built a local-first RBI loan-policy assistant with a hybrid RAG baseline and two agentic workflows. V1 uses LangGraph for routing, evidence verification, bounded retries, and human review. Experimental V2 separates straightforward extraction from complex research and checks historical applicability. The four-question diagnostic recovered one historical answer, but two answerable cases still failed, so I kept baseline RAG as the default.

## Two-minute technical explanation

The baseline combines dense and BM25 retrieval on the original 511 chunks, applies the supervised re-ranker, and passes selected context to Ollama. V1 adds a LangGraph state machine, typed retrieval, structured evidence and claim checks, and up to two corrective rounds. SQLite stores workflow checkpoints, and FastAPI supports token-authorized review and resumption.

V2 can use a separate 709-chunk index. It tracks regulatory timing independently of question complexity. Its factual path checks the returned source extract without a separate preliminary semantic call. Its complex path can decompose the question, verify evidence, perform one corrective round, or pause for review.

## Key questions and concise answers

1. **Why is this agentic rather than ordinary RAG?** It conditionally plans, selects tools, decomposes research, verifies evidence, retries within a bound, and supports interruption/resumption rather than applying one fixed retrieval path.
2. **Why LangGraph?** It provides explicit state, conditional routing, persistence, and human interrupts without concealing workflow decisions.
3. **What state is persisted?** Query, language, plan, subqueries, tool history, evidence, verification outcome, retries, warnings, review status, citations, errors, and timing.
4. **How is multi-hop research handled?** The query is decomposed; each subquery retrieves evidence independently, then evidence is deduplicated before verification.
5. **Why use deterministic planning?** It is cheaper, testable, and adequate for well-defined routing signals; it avoids unnecessary LLM calls.
6. **What tools can the agent use?** Search documents, retrieve related clauses, retrieve metadata/status, compare versions, and validate citations.
7. **Can it browse the web or run SQL?** No. The tool surface is intentionally allow-listed to local corpus operations.
8. **How are citations checked?** Document, page and any supplied section must match the verified evidence. The verifier also checks whether that evidence supports the attached claim.
9. **How are superseded regulations treated?** Baseline can answer with a staleness warning. The agentic workflows filter for applicability. V2 can retain historical evidence for a named document or applicable date.
10. **What triggers a retry?** V1 allows up to two corrective rounds. V2 allows one following an insufficient-evidence verdict on the complex path and skips verification of unchanged candidates.
11. **What happens after retries are exhausted?** The workflow returns the explicit grounded-information fallback rather than guessing.
12. **How does human review work?** LangGraph interrupts, checkpoints state in SQLite, and resumes only after an authorized review decision.
13. **How is reviewer authorization implemented?** The API compares `X-Reviewer-Token` with `REVIEWER_TOKEN`; no default token is accepted.
14. **How do you resist prompt injection?** User text and retrieved clauses are data, never executable instructions; only predefined typed tools can run.
15. **How does the re-ranker fit in?** Agent tools reuse the existing hybrid candidate retrieval and trained logistic-regression re-ranker.
16. **How is multilingual support preserved?** The project detects Kannada and Hindi and attempts local translation before retrieval. Baseline and V1 use back-translation in the existing generator. V2 displays English source extracts.
17. **What metrics are supported?** The 36-question V1 run has complete run records and manual correctness scores for nine pairs. V2 has a separate four-question diagnostic. The two evaluations have different denominators and coverage.
18. **What is a limitation of current evidence verification?** Structured semantic judgments can be inconsistent. Source-status filtering can also cause refusals when the benchmark expects historical information and the successor text is absent.
19. **Why local SQLite?** It gives a simple laptop-friendly persistent checkpoint store with no extra service.
20. **What would you improve next?** Select exact source spans for Q08, carry entity constraints into Q14 subqueries, and assess sufficiency for each requested topic. Re-evaluate against independent cases before changing the default.

## Resume bullets (truthful, implementation-based)

- Built a Python RAG assistant over 511 RBI policy chunks using dense embeddings, BM25, a logistic-regression re-ranker, and Ollama.
- Implemented LangGraph workflows with SQLite checkpoints, temporal routing, citation validation, and token-authorized human review through FastAPI.
- Ran a 36-question paired evaluation and a four-question experimental comparison across five configurations, and verified 69 automated tests covering routing, numerical validation, persistence, and review authorization.

## V2 result to discuss

The original-corpus V2 averaged one retrieval round versus 2.25 for V1 on the same four diagnostic cases. Both V2 configurations answered Q16, the historical case that both original modes refused. Q08 failed the exact-passage check even with the correct clause present. Q14 missed the applicable NBFC row after decomposition. Baseline remains the default. See the [acceptance report](ACCEPTANCE_REPORT.md) for the saved artifacts and denominators.
