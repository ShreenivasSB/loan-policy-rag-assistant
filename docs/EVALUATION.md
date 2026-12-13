# Reproducing evaluation

Use the project Python environment and start the configured Ollama service with llama3 and nomic-embed-text available.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.compare_evaluation
.\.venv\Scripts\python.exe -m pytest -q tests/test_held_out.py
```

The paired runner uses the same indexed corpus, generator model, hybrid retriever and re-ranker in both modes. It creates a timestamped directory under `data/evaluations`, saves every completed question immediately, and produces JSON and CSV when the run finishes. Workflow reviews stay pending until reviewed. Numerical answers, citations, evidence and complete workflow state are available for adjudication.

`answer_correctness` and `citation_accuracy` remain null until adjudicated. Citation presence cannot establish answer correctness. Historical context precision uses document and section-string matches, and historical context recall measures document coverage. These approximations do not establish factual entailment. The original lexical faithfulness metric is unsuitable as a factual correctness measure.

The 20 scenarios in `data/held_out_scenarios.json` run with controlled fixtures. They exercise workflow decisions and validation rules. Live model robustness and regulatory correctness require separate evaluation.

To inspect matched-pair latency, refusal and retrieval measurements, including from a run that is still in progress, pass its timestamped directory to `python -m src.evaluation_report`. The report includes traces, evidence references and answers for Q08, Q14, Q15, Q16 and Q25 as they become available.

For a focused replay of the previously failing questions:

```powershell
.\.venv\Scripts\python.exe -m src.compare_evaluation --query-ids Q08 Q14 Q15 Q16 Q25
```

The focused replay is a separate run. Compare each result with the acceptance criteria in `docs/BENCHMARK_FAILURES.md`.

To inspect the completed original run without changing its results:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation_report data/evaluations/20261208T135350Z
```

Keep that archived run unchanged, including its two baseline runtime errors. Use `--resume-dir` only for a separate, incomplete run whose writer has exited. Preserve the corpus and model configuration on resume. Completed cases and pending reviews are reused, and missing or errored cases are attempted again. The analyzer reads manual scores from `adjudication.json` and reports how many answers and citations were reviewed.

The [acceptance report](ACCEPTANCE_REPORT.md) distinguishes the full 36-question V1 run from the four-question V2 diagnostic and the separate Q14 replay. The V2 results support only the reported diagnostic cases.

The live held-out probe uses synthetic evidence for H07, H11 and H13, and real Ollama translations for H18 and H19. Other scenarios test deterministic rules or controlled failures. The fixture suite remains the source of coverage for those cases.

```powershell
.\.venv\Scripts\python.exe -m src.live_held_out data/evaluations/20261208T135350Z/held_out_live
```
