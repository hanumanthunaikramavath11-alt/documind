# DocuMind v1.1 — verification and citation repair update

This narrowly scoped update addresses seven failures observed in the laptop's
20-question Qwen benchmark:

| Case | Problem | Fix |
|---|---|---|
| q04 (both modes) | IP68 quote lacks explicit product name | Bounded same-chunk contextual NLI |
| q12 (semantic) | Storage quote lacks explicit Aurora subject | Bounded same-chunk contextual NLI |
| q20 (both modes) | "1 year" versus "one-year" plus pronoun | Simple cardinal normalization and contextual NLI |
| q07 (hybrid) | Wrong source sentence selected by model | Same-chunk exact sentence repair |
| q08 (hybrid) | Model echoes frequency question | Conservative exact source recovery with strong relevance |

The configured entailment threshold is unchanged (default 0.85). Numeric
values and common alphanumeric technical codes must still occur in the chosen
exact quote; numbers from other sentences cannot satisfy it. The verifier also
checks for a competing numeric field whose nonnumeric terms better match the
claim. It rejects the misleading recovery-time/recovery-point example even
though the NLI network scored the false pairing highly.

Context is restricted to an explicit heading and bounded preceding text from
the same retrieved chunk. Citation repair never searches another chunk or
document and never repairs fabricated IDs/quotes. Frequency-question recovery
is limited to an exact echo, explicit recurrence phrase, validated quote, and
lexical/cross-encoder relevance. The original echoed question remains withheld.
The NLI and reranker still have imperfect predictive accuracy; these checks
are targeted heuristics rather than mathematical guarantees.

## Validation

- Full expanded Pytest suite includes both real neural model tests and
  deterministic regression tests.
- `python -m evaluation.regression_v11` replays the exact seven known
  synthetic generated outputs using **real** embedding, retrieval, reranking
  and NLI. All seven passed in the build environment. The recorded results
  are in `evaluation/results_v11_replay.json`.
- Replaying known model outputs is not equivalent to a new full Qwen benchmark
  or independent held-out evaluation. A fresh full 20-case Qwen rerun is
  required on the laptop for an apples-to-apples comparison.
- The original extractive-profile answerability limitations remain. The update
  does not add whole-document summarization, general coreference, or streaming.

## Run on your installed project

After applying the update, reactivate the existing Python 3.12 environment.

```bash
DOCUMIND_RUN_NEURAL=1 python -m pytest -q
python -m evaluation.regression_v11
python -m evaluation.benchmark --profile standard \
    --output evaluation/laptop_qwen_results_v11.json
```

The benchmark uses the existing Ollama Qwen model. Keep the old
`evaluation/laptop_qwen_results.json` for comparison. No dependency, index format,
environment file, PDF, or stored vector change is required. Restart FastAPI after
updating the Python modules.
