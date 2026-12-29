# DocuMind v1.3 — question-conditioned evidence checks

## Why this update exists

The original 20-question development benchmark achieved 100% correctness on the student's v1.1 Qwen run. The larger, separately constructed 10-PDF, 50-question synthetic corpus exposed important failure modes. After examining its results to design v1.2 and v1.3, it is a **development/regression set**, not an untouched test. The PDFs, questions, references and scoring rules are unchanged.

### Measured Qwen baseline on the student's CPU laptop

| Metric | v1.1 semantic | v1.1 hybrid | v1.2 semantic | v1.2 hybrid |
|---|---:|---:|---:|---:|
| Questions | 50 | 50 | 50 | 50 |
| Hit@3 / Recall@3 | 100% | 100% | 100% | 100% |
| MRR@3 | .9542 | .9750 | .9542 | .9750 |
| Overall strict correctness | 62% | 60% | 68% | 68% |
| Answerable correctness | 55% | 52.5% | 77.5% | 77.5% |
| Citation precision | 96% | 96.15% | 82.35% | 82.35% |
| Literal quote accuracy | 100% | 100% | 100% | 100% |
| Unsupported-claim proxy | 4% | 3.85% | 17.65% | 17.65% |
| Refusal classification accuracy | 64% | 64% | 82% | 82% |
| Unanswerable refusal recall | 90% | 90% | 30% | 30% |
| Mean latency (ms) | 14,326.29 | 5,029.49 | 3,109.94 | 2,474.23 |

The v1.2 overall score improved at the cost of answering seven of ten unanswerable questions incorrectly. Refusal classification accuracy counts answerable non-refusals as well as correct negative refusals, so it concealed this regression. Literal quote accuracy of 100% likewise does not imply that the quotation answers the question. These are small, synthetic benchmark measurements, and runtime comparisons may be confounded by warm caches and system load.

### Causes found in v1.2 question-level records

| Failure class | Examples | v1.3 change |
|---|---|---|
| Related topic is not the requested attribute | h41, h46, h47, h49: transformer vs another architecture, charging duration vs frequency, range vs battery, capacity vs percentages | Question-conditioned constraints for architecture, requested relation, unit and response shape; missing facts fail closed where detectable. |
| Wrong table row | h25, h27: adjacent identifier rather than requested sensor/location | Bind explicit row key and column to the requested value, retain row and table header context. |
| Wrong temporal qualifier | h21, h30: historical revenue or inspection vs planned budget or next scheduled inspection | Distinguish dates, periods, and planned vs actual statements. |
| Similar but different attribute | h34: return policy vs warranty | Relation-focused evidence selection, separate document-scoped checks. |
| Lost conversation subject | h37, h39 | Preserve the referenced subject and current attribute separately. |
| Paraphrase selection errors | h18, h23: generic related passage or process | Question-conditioned sentence ranking, page diversity and literal span extraction followed by an independent checking call when needed. |

## Implementation

1. Existing extraction, OCR, index persistence, semantic retrieval, BM25, rank fusion and chunk reranking remain intact.
2. Parse the current query and previous subject separately. Expand the existing retrieved chunks into exact source sentences or table rows.
3. Filter candidates using generic compatibility checks (explicit identifiers, requested units, fields, dates, metric/relation qualifiers, missing-information statements). Rank remaining sentences by cross-encoder relevance and lexical focus, reserving representative evidence from multiple retrieved pages.
4. For an explicit unique table row and field, answer directly with that exact row as the evidence. For other questions Qwen proposes a candidate ID and an exact contiguous answer span in JSON. The server checks the response shape, allowed ID, literal span, quantity requirement and any bound table cell.
5. For ambiguous single-fact proposals, a second separately prompted model call extracts from the selected quote. Require agreement. Try a bounded alternative only if it independently passes extraction. A unique compatible relation-bound candidate can be accepted after one valid literal proposal. These are two calls to the same model, not independent learned models.
6. Only literal quotations are delivered, with validated source page and quote. The existing separate claim-verification endpoint retains numeric guards and NLI. The UI and benchmark JSON include the new generation trace; this is a debugging trace, not chain-of-thought or a calibrated probability.

The standard profile now uses `VerifiedAnswerGenerator`. The `offline` and explicit `--extractive` baselines retain their prior behavior. Settings `DOCUMIND_ANSWER_READER_TOP_N=6` and `DOCUMIND_ANSWER_CHECK_ATTEMPTS=2` have defaults; no new dependencies or index migration are needed.

## Install on WSL

Stop the running FastAPI and Streamlit processes first (Ctrl+C). Download the v1.3 ZIP into Windows Downloads.

```bash
cd ~/DocuMind
source .venv/bin/activate
backup="$HOME/DocuMind_v12_backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a documind evaluation frontend tests docs README.md pyproject.toml .env.example "$backup/"
unzip -o "/mnt/c/Users/hanum/Downloads/DocuMind_v1_3_Update.zip" -d ~/DocuMind
python -m pytest -q -m "not neural"
DOCUMIND_RUN_NEURAL=1 python -m pytest -q -m neural
python -m evaluation.holdout.validate
```

Existing .env, models, PDFs, frozen dataset and index are not overwritten. Run Ollama with the current configured model; restart FastAPI and Streamlit as usual.

### Evaluate without overwriting old results

Start with a targeted regression subset, then run both complete development benchmarks.

```bash
python -m evaluation.holdout_benchmark --profile standard \
  --ids h18 h21 h23 h25 h27 h30 h34 h37 h39 h41 h43 h45 h46 h47 h48 h49 \
  --output evaluation/holdout/laptop_qwen_targeted_v13.json

python -m evaluation.holdout_benchmark --profile standard \
  --output evaluation/holdout/laptop_qwen_results_v13.json

python -m evaluation.benchmark --profile standard \
  --output evaluation/laptop_qwen_results_v13.json
```

Use the complete run for comparisons, never report target-subset scores as overall accuracy. Report negative refusal recall, citation precision, answerable correctness, and latency together. Do not tune thresholds against the final unseen evaluation.

## Validation boundaries and limitations

- 97 deterministic unit/integration tests passed; 2 neural tests were not run because the HF weights are not available in this environment.
- Frozen data validation: 10 PDFs, 30 pages, 50 cases, 46 reference passages, checksums and gold quotes passed.
- The two 50-case recorded-page candidate audits retained gold evidence and answer strings for all 40 answerable cases and had empty compatible shortlists for all 10 negative cases in both modes. They use lexical shortlist scoring over reconstructed recorded pages, not the live neural retrieval/reranker. This measures candidate retention/filtering, NOT delivered-answer accuracy, and the same corpus informed development.
- See the measured diagnostic results in this update for the actual targeted Qwen replay and offline smoke tests. Full v1.3 standard-profile end-to-end quality and latency are **not measured yet**; run on the student's laptop.
- Model agreement and exact quotes do not prove correctness. The same local model can make correlated mistakes; strict rules can falsely reject legitimate paraphrases, rare units or unfamiliar document formatting. Unique-table checks require an explicit row key and field; no arbitrary arithmetic, date inference, or unit conversion is guaranteed. The model may still choose an irrelevant quote. Additional checks increase computation in ambiguous cases.
- The answer reader is primarily quote-grounded fact QA, not a general abstractive document summarizer. No new final unseen evaluation result is claimed.

After stabilizing, freeze the code and create a separate annotated corpus with documents and questions not used for any tuning. Preserve all measured results, including failures.

### Offline smoke-test results (measured in this execution environment)

| Dataset | Semantic correctness | Hybrid correctness |
|---|---:|---:|
| Original 20-case | 90% | 90% |
| 50-case development corpus | 52% | 56% |

The original offline benchmark preserved 95% refusal classification accuracy for both modes. These are hash-embedding/lexical extractive baselines, not Qwen/FAISS neural results. Both complete result JSONs are included.

### Targeted local Qwen replay (measured)

Reconstructed the pages in the student's recorded v1.2 hybrid results and ran the new answer reader using the local Qwen Ollama model and an explicitly lexical shortlist (the neural reranker weights were unavailable). On these 19 chosen diagnostic cases:

| Subset | v1.2 recorded result | v1.3 recorded-page replay |
|---|---:|---:|
| Selected answerable cases | 0/9 | 8/9 |
| Unanswerable cases | 3/10 | 10/10 |
| Total | 3/19 | 18/19 |

h18, h21, h25, h27, h30, h34, h37 and h39 passed; h23 falsely refused and remains a known failure. All ten negative cases refused appropriately. These cases were deliberately selected to diagnose prior errors, so this score is **not a new holdout accuracy measurement**, nor a strict like-for-like end-to-end neural comparison. The previous retrieval page records were reused; reconstructed chunks and the lexical shortlist may differ from live standard inference.

The archived JSONs include per-case evidence and traces. The audit and replay utilities require the existing frozen development dataset and a previously recorded result JSON supplied by the user; the update does not redistribute that uploaded JSON.

The production code was also tested after applying the update to a disposable copy of v1.2: 97 deterministic tests passed, 2 neural tests deselected. Run the actual standard profile on the laptop before judging the end-to-end impact.
