# Priority benchmark cases

The historical outcomes below come from the saved baseline report and original question labels. The 36-question V1 run is complete. The separate four-question V2 diagnostic and the Q14 follow-up are summarized in the [acceptance report](ACCEPTANCE_REPORT.md). An answer is judged against the source and the scope of the question.

| ID | Historical failure | Review criteria for the new pair |
| --- | --- | --- |
| Q08 | Cited the bank-credit-to-NBFC exclusion on page 2. The question asks for consumer retail exclusions, a different clause. | Indexed chunks 3 and 18 contain the commercial-bank consumer-credit exclusions. The label lists housing, education, vehicle and gold-secured loans. Do not add the NBFC-specific microfinance exclusion to that list. |
| Q14 | The top context contained only the consumer-credit circular. The answer refused because it did not cover both sides. | Indexed DLG chunk 49 says existing asset classification and provisioning norms continue irrespective of cover. That passage does not itself state the label's 90-day period. Check both issues separately, and require evidence for any asserted interaction or timeline. |
| Q15 | Retrieved both document names but failed to ground the comparative timelines. | Indexed Fair Practices Code chunk 341 gives one month and an RBI regional office. The legacy label says both documents lead to the Ombudsman in 30 days. Record label coverage and source support separately. |
| Q16 | Retrieved older DLG and digital lending documents and refused the proposed legal inference. | Indexed 2023 DLG chunk 34 explicitly addresses conforming arrangements and synthetic securitisation. The older README's claim that the corpus lacks that provision is incorrect. Both documents are marked superseded, and the question names the historical instruments. |
| Q25 | Retrieved consumer-credit material but refused. The question describes capital requirements, while the label concerns changes in risk weights. | Indexed chunks 3 and 18 provide the commercial-bank personal-loan risk-weight change. Check whether the answer distinguishes risk weights from a change in the capital ratio. |

For the new runs, `python -m src.evaluation_report <run-directory>` extracts each priority case's route, tools, evidence, verification result and answer when its artifact is available. Answer correctness requires adjudication.

## First fresh observation

Q01 completed in both modes. Baseline answered from the older DLG circular. Agentic mode refused after three retrieval rounds because the retrieved source was marked superseded and the question did not request a historical version. The existing benchmark marks Q01 answerable. This is an answerable-query refusal under the legacy labels and identifies a corpus coverage gap for current-mode assessment. Benchmark correctness and current regulatory applicability require separate judgments.

The fresh Q08 baseline reproduced the original scope error. Its top four included chunks 20 and 5 from the consumer-credit section, but neither contains the full commercial-bank exclusion list. It selected chunk 22, which is the bank-credit-to-NBFC clause. The indexed commercial-bank exclusion chunks 3 and 18 did not appear in the recorded top four.

The fresh Q08 agentic trace took the factual route, called search and related-clause retrieval, and exhausted two corrective attempts. It surfaced chunk 18, which answers the question. Verification nevertheless reported zero eligible relevant clauses and insufficient evidence. The agent refused in 232.7 seconds. Both answers score zero on benchmark correctness. The agent avoided the misleading scope but did not resolve the question.

In the experimental V2 diagnostic, Q08 retrieved the correct clause but failed exact-passage validation. The Q14 follow-up produced three distinct queries but did not retrieve the indexed NBFC risk-weight row. Both cases remain unresolved. Better span selection and entity-aware evidence sufficiency are future work.
