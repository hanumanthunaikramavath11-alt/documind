# DocuMind v1.3 — frozen-system evaluation

## Executive summary

DocuMind is a local CPU-first PDF assistant using FAISS, dense embeddings, BM25, a compact cross-encoder and Qwen 2.5 through Ollama. The final system was frozen before a new 40-document, 100-question synthetic test set was authored. No production retrieval or answering code was changed in response to the final results. This is a fresh synthetic test, not an external real-world benchmark or independently human-annotated dataset.

**Main result:** the fresh test achieved 70% semantic-only answer correctness and 69% hybrid answer correctness, with 100% retrieval Recall@3 in both modes. Hybrid ranked the relevant pages higher (MRR@3 .9437 → .9875), but this did not translate into better answers. Both modes correctly answered 58 of the 80 answerable questions. This exposes a meaningful answerability and grounding bottleneck beyond retrieval.

## Data and protocol

| Split | PDFs | Questions | Purpose |
|---|---:|---:|---|
| Original development | 4 | 20 | Initial build, regression checks |
| Larger development | 10 | 50 | Diagnosis and engineering iterations v1.1–v1.3 |
| Fresh synthetic test | 40 | 100 | Evaluate frozen v1.3 without further tuning |

The fresh set contains 80 answerable and 20 deliberately unanswerable questions: 22 factual, 20 paraphrased, 10 table, 8 OCR, 10 comparison, and 10 follow-up cases. There are 80 physical pages (two per document), including 16 image-only pages and 10 actual tables; 90 gold evidence passages are validated. See [corpus details and limitations](final_corpus/README.md).

The same assistant authored both the software and the synthetic benchmark. Several questions intentionally share documents or passages. This is not a random sample of real-world queries; the test is a fresh, limited synthetic evaluation. All PDF and dataset checksums were frozen before testing. The runner verifies application and reused scoring-module checksums. It indexes documents into a temporary directory, uses fixed K=3 and identical answer-selection logic in both modes, alternates mode order across questions, and excludes index construction and nonscored warm-up from latency.

The student's terminal output reports complete runs, not the full trace-bearing JSON. The included [terminal summary](final_corpus/laptop_v13_terminal_summary.json) was parsed from that output, and aggregate counts and means reconcile with all 200 printed case rows. Individual generated answers, citations, retrieved pages, actual model configuration and on-laptop checksum fields are not present in the supplied log. The benchmark command shown used standard profile and default code-drift protection. Do not present the derived summary as the full evaluation runner artifact.

Reported hardware: Intel i5-13420H, 16 GB RAM, CPU-only, Windows 11/WSL Ubuntu. The standard source defaults use all-MiniLM-L6-v2, ms-marco-MiniLM-L-6-v2 and local Qwen2.5:1.5b. Configuration or exact model-weight digests for this laptop run are not independently established from the terminal output.

## Final fresh-test measurements

| Metric | Semantic + Qwen | Hybrid + Qwen |
|---|---:|---:|
| Cases | 100 | 100 |
| Retrieval Hit@3 | 100% | 100% |
| Recall@3 | 100% | 100% |
| MRR@3 | .9437 | .9875 |
| Overall strict correctness | 70% | 69% |
| Answerable correctness | 72.5% | 72.5% |
| Citation precision (gold pages) | 82.93% | 81.93% |
| Literal quote accuracy | 100% | 100% |
| All gold pages cited (answerable cases) | 73.75% | 73.75% |
| Unsupported-claim proxy | 17.07% | 18.07% |
| Refusal classification accuracy | 77% | 76% |
| Unanswerable refusal recall | 60% | 55% |
| Mean latency | 2568.33 ms | 2886.50 ms |
| Median latency | 2126.51 ms | 3009.37 ms |
| P95 latency | 6597.48 ms | 6086.79 ms |
| Delivered claims / citations | 82 / 82 | 83 / 83 |

### Per-category strict correctness

| Category | Semantic | Hybrid |
|---|---:|---:|
| Factual | 20/22 | 20/22 |
| Paraphrase | 9/20 | 9/20 |
| Table | 9/10 | 9/10 |
| OCR | 6/8 | 6/8 |
| Comparison | 9/10 | 9/10 |
| Follow-up | 5/10 | 5/10 |
| Unanswerable | 12/20 | 11/20 |
| Overall | 70/100 | 69/100 |

## Development experiments — NOT fresh-test results

The 50-question development results were measured by the student after each update. They informed the design and must not be used as the project's headline unseen accuracy.

| Hybrid + Qwen, same 50 development cases | v1.1 | v1.2 | v1.3 |
|---|---:|---:|---:|
| Strict correctness | 60% | 68% | 92% |
| Answerable correctness | 52.5% | 77.5% | 90% |
| Recall@3 | 100% | 100% | 100% |
| MRR@3 | .9750 | .9750 | .9750 |
| Citation precision | 96.15% | 82.35% | 97.73% |
| Unsupported-claim proxy | 3.85% | 17.65% | 2.27% |
| Negative refusal recall | 90% | 30% | 100% |
| Refusal classification accuracy | 64% | 82% | 96% |
| Mean latency (ms) | 5029.49 | 2474.23 | 2325.40 |

The 20-question original development benchmark was 100% correct in the v1.1 Qwen run and 90% in v1.3 (both modes). These regressions and the fresh-test results should be reported, not hidden. See [earlier experimental results](REPORT.md) and [v1.3 changes](../docs/V1_3_UPDATE.md).

## Failure analysis and trade-offs

- With both modes reaching 100% recall, retrieval misses at the measured page level do not explain the fresh-test errors. The correct quote can still be absent from the final shortlist or rejected, a different fact can be returned from the correct page, or a model can answer a question not supported by a source.
- On hybrid, 11/20 paraphrased questions, 5/10 follow-ups, 2/8 OCR questions, 2/22 factual questions, 1/10 table cases, and 1/10 comparison cases failed. Nine of 20 unanswerable questions were not correctly refused. Both modes falsely refused 15 of 80 answerable queries (derived from refusal metrics); a further seven answerable queries were non-refused but incorrect by strict scoring.
- All 30 semantic failure IDs also failed in hybrid; hybrid additionally failed f070. Neither mode corrected a failure unique to the other. This supports investigation of the shared answering policy rather than assuming the retrieval stack needs more tuning.
- Several failed paraphrase cases finished very quickly, consistent with a possible compatibility or candidate rejection before an Ollama call. Some failed cases took seconds, consistent with model inference. This is only a timing-based hypothesis: per-case generation traces and actual outputs are needed to establish causes. OCR questions failing does not prove OCR itself failed; the gold OCR pages were retrieved.
- The 100% literal quote rate is provenance evidence, not correctness. 68/83 hybrid citations were on gold pages. The remaining 15/83 claims were flagged by the benchmark proxy; it is not a human semantic hallucination rate.
- Hybrid MRR improved by .0438 absolute (4.38 points on a 0–100 scale) compared with semantic, while overall correctness decreased by one question and mean latency was approximately 12.4% higher. These are observations from one run, not statistical proof of generalization or a causal speedup. The 50-case and 100-case test sets differ, so their 23-point score difference is a generalization gap on these corpora, not a like-for-like degradation.

### Untouched-test rule and future work

Preserve this result as the v1.3 snapshot. Do not tune on the failures and continue calling this corpus unseen. Future versions should improve on separate training/development material, including:
1. Entity-preserving standalone query rewriting and a longer context memory.
2. A calibrated answerability gate that jointly estimates support for the requested attribute, not just topic.
3. A stronger quantitative/table reader and diverse paraphrase testing.
4. Human review of actual answer claims and citations; alternate valid answer formulations should be accepted with a separately versioned scoring policy.
5. Longer, independently selected real-world documents with multi-column and mixed OCR layouts, and genuinely independent adjudication.

## Metric definitions

- Hit@K is the fraction of answerable cases with at least one gold page in first K distinct retrieved pages. Recall@K averages the fraction of required gold pages retrieved. MRR averages reciprocal rank of the first relevant page.
- Strict correctness requires all expected answer strings/alternatives, exact gold page set, and literal citation validity, with source-attributed comparison checks; correct refusals pass negative cases.
- Refusal classification accuracy includes answerable cases that return anything without refusal. Negative refusal recall counts only unanswerable cases correctly refused.
- Citation precision is gold-page citations divided by all emitted citations. Quote accuracy requires that quoted text occurs in the source (whitespace-normalized).
- Unsupported-claim proxy flags an emitted claim with missing/off-gold/nonliteral citations. Correct-page quotations can still be irrelevant. Do not label this a verified semantic hallucination rate.

## Reproduce without changing the system

```bash
python -m evaluation.holdout.validate
python -m evaluation.final_corpus.validate
python -m evaluation.final_benchmark --profile standard \
  --output evaluation/final_corpus/laptop_qwen_final_v13_repeat.json
```

Use a new output filename; previously completed result files must not be replaced. Save the full runner JSON if possible. Review the [human review template](final_corpus/review_template.csv). Repeating the same test measures reproducibility, not independence. The [offline smoke benchmark](final_corpus/results_offline_smoke.json) completed in the build environment at 55% semantic and 56% hybrid; it is a deliberately separate hash-embedding/lexical extractive branch, not neural Qwen.
