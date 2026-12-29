# DocuMind historical v1.0 measured evaluation

> For the final v1.3 development and fresh-test measurements, methodology and limitations, see [FINAL_REPORT.md](FINAL_REPORT.md). The measurements below are preserved as historical initial-build experiments, not results of frozen v1.3.

Dataset: four original synthetic PDF documents, 12 physical pages, 20 manually labeled questions (16 answerable, 4 unanswerable, including comparison and follow-up questions). No paid APIs or external judge.

Both retrieval methods use the same answer/verification policy within a profile. Baseline: FAISS cosine only. Improved: dense + BM25 RRF, followed by cross-encoder (neural) or lexical reranking (offline). K=3 for all runs, measured in the Linux CPU build environment, not the student's laptop. Indexing time includes lazy model startup. Per-question latency excludes initial warm-up; timings vary with background task contention.

## Offline deterministic + quotation

Data: `results_offline.json`. Completed: **True**. Indexing: 322.93 ms; 4 documents, 12 chunks.
Cases: q01, q02, q03, q04, q05, q06, q07, q08, q09, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19, q20.

| Metric | Semantic only | Hybrid + rerank |
|---|---:|---:|
| Hit@K | 100.00% | 100.00% |
| Recall@K | 100.00% | 100.00% |
| MRR@K | 100.00% | 100.00% |
| Answer correctness | 90.00% | 90.00% |
| Citation precision | 94.74% | 94.74% |
| Quote accuracy | 100.00% | 100.00% |
| Unsupported claim proxy | 5.26% | 5.26% |
| Refusal accuracy | 95.00% | 95.00% |
| Negative refusal recall | 75.00% | 75.00% |
| Mean ms | 3.51 | 3.35 |
| Median ms | 2.21 | 2.21 |
| P95 ms | 12.86 | 10.43 |

| Retrieval | Cases | Correct | Claims | Withheld | Citations |
|---|---:|---:|---:|---:|---:|
| semantic | 20 | 18 | 19 | 0 | 19 |
| hybrid | 20 | 18 | 19 | 0 | 19 |

**Observed failures (all failed case IDs, answers as recorded):**

- semantic, q18: What is the exact purchase price of the Aurora A2? — Aurora A2 uses Bluetooth 5.3 and supports the Nimbus mobile app. [Aurora_Handbook.pdf, p. 2]
- semantic, q20: What is Boreal B4's warranty duration? — Boreal B4 \| Product handbook [Boreal_Handbook.pdf, p. 1]
- hybrid, q18: What is the exact purchase price of the Aurora A2? — The Aurora A2 return period is 30 calendar days from purchase. [Aurora_Handbook.pdf, p. 3]
- hybrid, q20: What is Boreal B4's warranty duration? — Boreal B4 \| Product handbook [Boreal_Handbook.pdf, p. 1]

## Real neural retrieval + quotation

Data: `results_neural_extractive.json`. Completed: **True**. Indexing: 11566.82 ms; 4 documents, 12 chunks.
Cases: q01, q02, q03, q04, q05, q06, q07, q08, q09, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19, q20.

| Metric | Semantic only | Hybrid + rerank |
|---|---:|---:|
| Hit@K | 100.00% | 100.00% |
| Recall@K | 100.00% | 100.00% |
| MRR@K | 93.75% | 96.88% |
| Answer correctness | 90.00% | 90.00% |
| Citation precision | 89.47% | 89.47% |
| Quote accuracy | 100.00% | 100.00% |
| Unsupported claim proxy | 10.53% | 10.53% |
| Refusal accuracy | 95.00% | 95.00% |
| Negative refusal recall | 75.00% | 75.00% |
| Mean ms | 78.38 | 1208.90 |
| Median ms | 45.63 | 790.77 |
| P95 ms | 192.44 | 3494.89 |

| Retrieval | Cases | Correct | Claims | Withheld | Citations |
|---|---:|---:|---:|---:|---:|
| semantic | 20 | 18 | 19 | 0 | 19 |
| hybrid | 20 | 18 | 19 | 0 | 19 |

**Observed failures (all failed case IDs, answers as recorded):**

- semantic, q18: What is the exact purchase price of the Aurora A2? — The Aurora A2 return period is 30 calendar days from purchase. [Aurora_Handbook.pdf, p. 3]
- semantic, q20: What is Boreal B4's warranty duration? — Boreal B4 \| Service policy [Boreal_Handbook.pdf, p. 3]
- hybrid, q18: What is the exact purchase price of the Aurora A2? — The Aurora A2 return period is 30 calendar days from purchase. [Aurora_Handbook.pdf, p. 3]
- hybrid, q20: What is Boreal B4's warranty duration? — Boreal B4 \| Service policy [Boreal_Handbook.pdf, p. 3]

## Real Qwen/Ollama generation + verification (pre-comparison-gate patch)

Data: `results_qwen_pre_gate.json`. Completed: **True**. Indexing: 13871.00 ms; 4 documents, 12 chunks.
Cases: q01, q05, q13, q15, q16, q18.

| Metric | Semantic only | Hybrid + rerank |
|---|---:|---:|
| Hit@K | 100.00% | 100.00% |
| Recall@K | 100.00% | 100.00% |
| MRR@K | 100.00% | 100.00% |
| Answer correctness | 100.00% | 83.33% |
| Citation precision | 100.00% | 100.00% |
| Quote accuracy | 100.00% | 100.00% |
| Unsupported claim proxy | 0.00% | 0.00% |
| Refusal accuracy | 100.00% | 83.33% |
| Negative refusal recall | 100.00% | 100.00% |
| Mean ms | 17530.67 | 11807.50 |
| Median ms | 20999.14 | 12336.41 |
| P95 ms | 23758.87 | 25100.30 |

| Retrieval | Cases | Correct | Claims | Withheld | Citations |
|---|---:|---:|---:|---:|---:|
| semantic | 6 | 6 | 5 | 1 | 5 |
| hybrid | 6 | 5 | 3 | 1 | 3 |

**Observed failures (all failed case IDs, answers as recorded):**

- hybrid, q13: Compare operating time per charge. — I could not find sufficient verified evidence in the selected documents to answer this question.

## Targeted comparison regression (final evidence gate)

The paired Qwen benchmark found a false refusal on q13: both direct source pages were retrieved, yet their single-document cross-encoder scores (0.329 and 0.278) fell below the 0.35 threshold. The final code permits comparison-only candidates that pass both dense cosine and lexical coverage thresholds, before the same LLM and verification steps. The targeted regression is a separate run, not a replacement row in the paired benchmark.

Passed: **True**; measured cold end-to-end latency: 26031.34 ms.

The Aurora A2 operating time is 18 hours per charge. [Aurora_Handbook.pdf, p. 1]

The Boreal B4 operating time is 24 hours per charge. [Boreal_Handbook.pdf, p. 1]

## Metric interpretation

- Retrieval accuracy (Hit@K): share of answerable questions with any gold page in first K distinct pages.
- Recall@K: per-question fraction of gold pages retrieved, averaged over answerable cases. MRR@K: mean reciprocal rank of first gold page.
- Answer correctness: correct refusal or all expected substrings present and exact required gold page set cited. The exact string-based judge may miss equivalent paraphrases.
- Citation precision: citations on labeled gold pages divided by all emitted citations; quote accuracy independently checks literal source presence allowing whitespace normalization.
- **Hallucination rate proxy**: emitted claims with any incorrect gold-page/literal citation divided by emitted claims; a non-refusal on an unanswerable case has no gold page and is counted as unsupported. This measures observable bad grounding/relevance, not semantic hallucination in general. True factual hallucination rate is not established by this tiny benchmark; manual semantic review is necessary.
- Refusal accuracy: matches expected refusal status; negative refusal recall: fraction of negative cases correctly refused.
- Mean, median and p95 latency are measured backend milliseconds (external hardware not tested).

## Discussion

Neural retrieval is the important portfolio comparison: the full 20-case run uses real Sentence Transformers, FAISS, BM25 and cross-encoder inference while using a fixed quotation generator to isolate ranking behavior. The smaller Qwen run separately measures actual local generative inference, including NLI. Do not compare case subsets as though they were identical test populations.

The synthetic corpus is small, so recall may saturate. In extractive runs, a topical quotation can be irrelevant to the question (e.g., a purchase return period when asked for purchase price); exact citation does not prove answer correctness. Lower false-positive rates need calibrated answerability checks, richer independent data, and human claim review. Reranking adds CPU compute but may improve first relevant page rank. Results are development metrics and cannot establish expected performance on arbitrary user PDFs.

## Reproduce

```bash
python -m scripts.make_samples
python -m evaluation.benchmark --profile offline --output evaluation/results_offline.json
python -m evaluation.benchmark --profile standard --extractive --output evaluation/results_neural_extractive.json
# With Ollama running and Qwen pulled:
python -m evaluation.benchmark --profile standard --ids q01 q05 q13 q15 q16 q18 --output evaluation/results_qwen_rerun.json
python -m evaluation.report
```

Omit --ids for a full 20-case Qwen run (slower). The benchmark checkpoints completed cases to JSON and marks completion only after both modes finish.
