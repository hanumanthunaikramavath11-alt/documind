# DocuMind development measurements (student laptop)

Based on the terminal outputs supplied by the student. The 50-question dataset was used for diagnosis and tuning; none of these scores are independent final-test measurements.

| Hybrid RAG + Qwen, 50 cases | v1.1 | v1.2 | v1.3 |
|---|---:|---:|---:|
| Strict overall correctness | 60% | 68% | 92% |
| Answerable correctness | 52.5% | 77.5% | 90% |
| Hit@3 | 100% | 100% | 100% |
| Recall@3 | 100% | 100% | 100% |
| MRR@3 | .9750 | .9750 | .9750 |
| Citation precision | 96.15% | 82.35% | 97.73% |
| Literal quote accuracy | 100% | 100% | 100% |
| Unsupported-claim proxy | 3.85% | 17.65% | 2.27% |
| Refusal classification accuracy | 64% | 82% | 96% |
| Unanswerable refusal recall | 90% | 30% | 100% |
| Mean latency (ms) | 5029.49 | 2474.23 | 2325.40 |

For v1.3 semantic + Qwen, strict correctness is also 92%, MRR@3=.9542, citation precision=97.73%, unanswerable refusal recall=100%, and mean latency=2742.52 ms. Semantic and hybrid have identical accuracy on this particular development set, although hybrid improved rank and measured latency compared with semantic. Timing comparisons are affected by order, caching and load.

The original 20-case v1.3 run measured 90% answer correctness for both semantic and hybrid, 94.74% citation precision, 75% negative refusal recall, and 95% refusal classification accuracy. Hybrid mean latency was 2379.47 ms. This is a regression in answer correctness relative to the 100% original v1.1 run. Failed cases: q08, q18. The 50-case failures were h15, h17, h18, h23. No per-case answer traces were supplied in this terminal log, so causes are not assumed.

Freeze v1.3 and evaluate the new corpus without modifying the RAG pipeline. Do not select a version using the final benchmark outcomes and present the same benchmark as unseen.
