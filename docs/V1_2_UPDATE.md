# DocuMind v1.2 — evidence-selection update

This update was developed after examining the student's **complete** 50-question synthetic holdout runs (neural extractive and Qwen, both semantic and hybrid). The PDFs, labels, scoring rules, and historical benchmark JSON files are unchanged. Because we inspected failures and used them to design this update, the 50-case corpus is now a **development/regression set**, not an untouched final test.

## Measured baseline on the student's CPU laptop (v1.1)

| Metric | Semantic extractive | Hybrid extractive | Semantic Qwen | Hybrid Qwen |
|---|---:|---:|---:|---:|
| Hit@3 | 1.000 | 1.000 | 1.000 | 1.000 |
| Recall@3 | 1.000 | 1.000 | 1.000 | 1.000 |
| MRR@3 | .9542 | .9750 | .9542 | .9750 |
| Answer correctness proxy | .52 | .52 | .62 | .60 |
| Answerable correctness | .575 | .575 | .55 | .525 |
| Citation precision | .8333 | .8333 | .9600 | .9615 |
| Literal quote accuracy | 1.000 | 1.000 | 1.000 | 1.000 |
| Unsupported-claim proxy | .1667 | .1667 | .0400 | .0385 |
| Refusal accuracy | .64 | .64 | .64 | .64 |
| Unanswerable refusal recall | .30 | .30 | .90 | .90 |
| Mean latency (ms) | 9.62 | 270.10 | 14326.29 | 5029.49 |

The Qwen modes each answered 23 of 40 answerable questions and falsely refused 17. The apparent correctness conditional on answering was 22/23 and 21/23 respectively; one unanswerable question received a response in each mode. The problem is not recall of gold pages on this corpus, but selection of the answering proposition and the verifier's false negatives. Latency measurements were semantic-first and may be influenced by warm caches and system load.

## Case-level failure analysis

| Failure | Observed v1.1 case evidence | v1.2 change |
|---|---|---|
| Line wrapping mistaken for sentence boundaries | h01 cited "The random seed for model" without "initialization was 37." h19 cited a fragment "The staff member"; h20, h22 and h24 were similarly cut. | Build evidence units at query time using paragraph boundaries and sentence punctuation, rejoining visual line wraps. Preserve original source offsets via whitespace-normalized literal matching. |
| NLI false negatives and question echo | h05 cited the correct 90-minute sentence yet NLI rejected the paraphrase at .0695; h08 echoed the question; h10 proposed a bare number. | Separate the answer-selection task from claim entailment. Qwen returns constrained evidence IDs only. Server quotes the selected complete source; independently submitted claims still use the original numeric/NLI verifier. |
| Table rows lacking column meaning | h26 and h27 cited flattened layout text, omitting column headers. | Prefer serialized table rows; present column headings as selection context, exclude duplicate flattened rows, allow short exact table rows as whole-line citations. |
| Comparison generation mixed entities | h36 generated a Juniper claim with Rowan's weight; h32 echoed the comparison. | Run one locally scoped selection per document. Require all requested source documents before returning a comparison. No model-generated number or entity label enters the answer. |
| Earlier turn distracts from current attribute | h37 answered the previous warranty question instead of the current return-period question; h39's paraphrase was rejected. | Rank evidence using the current question; provide previous question and document scope as separate prompt fields. The prior turn identifies the subject, not the requested attribute. |
| Missing information treated as a positive answer | h44 and h50 gave a sentence explicitly stating the requested quantity was not specified. | Preserve explicit missing-information statements as a selectable refusal signal for positive fact questions; yes/no questions and explicit questions about missing facts remain eligible. |
| Irrelevant snippets can still have literal quotes | Experimental replay of h05 initially selected visitor registration instead of duration. | Apply narrow duration/count/rate response-shape checks and a direct lexical-field dominance guard when a strong quantity-field match exists. Limit single-fact responses to one selected quotation. |

Across the two v1.1 Qwen runs, 49 claims were withheld: 40 for insufficient NLI entailment, 6 for a number absent from selected evidence, and 3 for a generated question. The answer-generation design itself contributed to failures, not solely the NLI threshold.

## Updated architecture

1. PDF ingestion, OCR, tables, chunking, FAISS/SQLite, BM25 and chunk retrieval are unchanged.
2. For standard QA, use all retrieved top-K chunks (rather than dropping entire pages with moderate relevance). Derive complete evidence units, then run a shared sentence-level cross-encoder ranking stage.
3. Keep a compact shortlist (default 10 units, threshold .20). A modest lexical backstop applies with explicit per-document comparison scope. Evidence shortlist settings are **not calibrated probabilities**.
4. Qwen selects IDs from a structured JSON schema with an enum of allowed IDs; missing/invalid results fail closed. The model's free-form text is never presented. Exact quote offsets are validated before return.
5. Independent claim verification through `/verify` still uses exact quotes, numeric consistency, competing-field detection and NLI. The NLI network is not a semantic judge of every quote-only QA answer.
6. The old extractive/offline configuration still works, now using complete evidence units.

This is a constrained, quote-grounded generative RAG design. It is not a general abstractive summarizer. Ranking, response-shape and missing-information filters are imperfect; even an exact source quotation can answer the wrong question. Numeric guards do not understand arbitrary units, dates, negation, or multi-step arithmetic. Table headers may be unavailable if a very long table spans independent chunks. Neural sentence reranking adds compute to semantic answering; Qwen prompt and output are smaller, but end-to-end latency must be measured on the laptop.

## Install on the existing project (WSL)

Download the update archive into Windows Downloads. Stop the FastAPI process (Ctrl+C in that terminal) and Streamlit before applying it. Keep a source-code backup or git commit.

```bash
cd ~/DocuMind
source .venv/bin/activate
mkdir -p ~/DocuMind_v11_backup
cp -a documind evaluation tests docs README.md pyproject.toml .env.example ~/DocuMind_v11_backup/
unzip -o "/mnt/c/Users/hanum/Downloads/DocuMind_v1_2_Update.zip" -d ~/DocuMind
python -m pytest -q -m "not neural"
DOCUMIND_RUN_NEURAL=1 python -m pytest -q -m neural
python -m evaluation.holdout.validate
```

No packages, Python version, existing `.env`, stored index, PDFs, or evaluation input labels need changing. The new evidence settings have defaults; optionally set `DOCUMIND_EVIDENCE_RELEVANCE_THRESHOLD=0.20` and `DOCUMIND_EVIDENCE_TOP_N=10` in your existing .env. Restart FastAPI/Streamlit when ready.

## Re-evaluate without overwriting historical scores

Ollama must be running with the existing Qwen model. Start with the original 20-case regression benchmark, then the now-development 50-case benchmark:

```bash
python -m evaluation.benchmark --profile standard \
  --output evaluation/laptop_qwen_results_v12.json
python -m evaluation.holdout_benchmark --profile standard \
  --output evaluation/holdout/laptop_qwen_results_v12.json
```

The extractive comparison is optional:

```bash
python -m evaluation.holdout_benchmark --profile standard --extractive \
  --output evaluation/holdout/laptop_neural_results_v12.json
```

For a fast developer diagnostic, use `--ids h01 h05 h08 h17 h25 h26 h31 h36 h37 h44 h50` with the holdout runner and save to a distinct file. Do not present a subset as a full benchmark. The replay utility is optional and only diagnoses generation from previously retrieved pages; it is not a full RAG test.

## Validation in the execution environment

- 65 deterministic tests passed, including the original regression suite and 21 new tests; 2 neural tests were not run. No neural weights were available in this execution session.
- Original 20-case offline benchmark completed: both modes preserved 90% answer correctness and 95% refusal accuracy (matching v1.1).
- 50-case offline benchmark completed: semantic 52%, hybrid 56% strict answer correctness. This is a hash-embedding/lexical smoke test, not neural Qwen performance.
- Local Qwen replay from recorded retrieved pages uses a lexical shortlist (no new neural retrieval). See the measured replay note accompanying this update. The full standard Qwen benchmark is **not yet measured for v1.2**.
- No benchmark-specific questions, answers, document identities or labels are hardcoded into the production pipeline. The change is generic and the original labels remain frozen.

The next evaluation should use a fresh independently annotated document corpus after v1.2 is stabilized. Do not claim the 50-case development results as unseen performance.
