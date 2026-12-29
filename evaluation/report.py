"""Create a readable report from benchmark JSON files, never hardcoded metrics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [
    ("Offline deterministic + quotation", "results_offline.json"),
    ("Real neural retrieval + quotation", "results_neural_extractive.json"),
    ("Real Qwen/Ollama generation + verification (pre-comparison-gate patch)", "results_qwen_pre_gate.json"),
    ("Optional final-code Qwen rerun", "results_qwen_rerun.json"),
]
COLUMNS = [
    ("Hit@K", "retrieval_accuracy_hit_at_k"),
    ("Recall@K", "recall_at_k"), ("MRR@K", "mrr_at_k"),
    ("Answer correctness", "answer_correctness"), ("Citation precision", "citation_accuracy_precision"),
    ("Quote accuracy", "citation_quote_accuracy"), ("Unsupported claim proxy", "unsupported_claim_rate_proxy"),
    ("Refusal accuracy", "refusal_accuracy"), ("Negative refusal recall", "negative_refusal_recall"),
    ("Mean ms", "mean_latency_ms"), ("Median ms", "median_latency_ms"), ("P95 ms", "p95_latency_ms"),
]


def fmt(value, key):
    if value is None:
        return "N/A"
    if key.endswith("_ms"):
        return f"{value:.2f}"
    return f"{100*value:.2f}%"


def main():
    lines = ["# DocuMind measured evaluation", "",
             "Dataset: four original synthetic PDF documents, 12 physical pages, 20 manually labeled questions "
             "(16 answerable, 4 unanswerable, including comparison and follow-up questions). No paid APIs or external judge.", "",
             "Both retrieval methods use the same answer/verification policy within a profile. Baseline: FAISS cosine only. "
             "Improved: dense + BM25 RRF, followed by cross-encoder (neural) or lexical reranking (offline). "
             "K=3 for all runs, measured in the Linux CPU build environment, not the student's laptop. "
             "Indexing time includes lazy model startup. Per-question latency excludes initial warm-up; "
             "timings vary with background task contention.", ""]
    for label, file in FILES:
        path = ROOT / file
        if not path.exists() and file == "results_qwen_rerun.json":
            continue
        if not path.exists():
            lines += [f"## {label}", "", "No saved measurement; not included in metrics.", ""]
            continue
        j = json.loads(path.read_text())
        lines += [f"## {label}", "", f"Data: `{file}`. Completed: **{j.get('complete', True)}**. "
                  f"Indexing: {j['indexing_ms']:.2f} ms; {j['documents']} documents, {j['chunks']} chunks.",
                  f"Cases: {', '.join(j.get('case_ids', [])) or 'all 20'}.", "",
                  "| Metric | Semantic only | Hybrid + rerank |", "|---|---:|---:|"]
        for name,key in COLUMNS:
            values = [fmt(j["results"][m]["metrics"].get(key), key) if m in j["results"] else "Not run"
                      for m in ("semantic","hybrid")]
            lines.append(f"| {name} | {values[0]} | {values[1]} |")
        lines += ["", "| Retrieval | Cases | Correct | Claims | Withheld | Citations |", "|---|---:|---:|---:|---:|---:|"]
        for m,r in j["results"].items():
            mm=r["metrics"]
            lines.append(f"| {m} | {mm['questions']} | {sum(c['correct'] for c in r['cases'])} | "
                         f"{mm.get('delivered_claims',mm.get('generated_claims'))} | {mm['withheld_claims']} | {mm['citations']} |")
        lines += ["", "**Observed failures (all failed case IDs, answers as recorded):**", ""]
        failures=[(m,c) for m,r in j["results"].items() for c in r["cases"] if not c["correct"]]
        if failures:
            for m,c in failures:
                answer=c["answer"].replace("\n"," ").replace("|","\\|")
                lines.append(f"- {m}, {c['id']}: {c['question']} — {answer}")
        else:
            lines.append("- None in this measured run; this is not a guarantee of general accuracy.")
        lines.append("")
    regression = ROOT / "results_comparison_regression.json"
    lines += ["## Targeted comparison regression (final evidence gate)", "",
              "The paired Qwen benchmark found a false refusal on q13: both direct source pages were retrieved, yet their single-document cross-encoder scores (0.329 and 0.278) fell below the 0.35 threshold. "
              "The final code permits comparison-only candidates that pass both dense cosine and lexical coverage thresholds, before the same LLM and verification steps. The targeted regression is a separate run, not a replacement row in the paired benchmark.", ""]
    if regression.exists():
        data = json.loads(regression.read_text())
        lines += [f"Passed: **{data['passed']}**; measured cold end-to-end latency: {data['answer']['latency_ms']:.2f} ms.",
                  "", data['answer']['answer'], ""]
    else:
        lines += ["The real-model regression result is not yet available.", ""]
    lines += ["## Metric interpretation", "",
              "- Retrieval accuracy (Hit@K): share of answerable questions with any gold page in first K distinct pages.",
              "- Recall@K: per-question fraction of gold pages retrieved, averaged over answerable cases. MRR@K: mean reciprocal rank of first gold page.",
              "- Answer correctness: correct refusal or all expected substrings present and exact required gold page set cited. The exact string-based judge may miss equivalent paraphrases.",
              "- Citation precision: citations on labeled gold pages divided by all emitted citations; quote accuracy independently checks literal source presence allowing whitespace normalization.",
              "- **Hallucination rate proxy**: emitted claims with any incorrect gold-page/literal citation divided by emitted claims; a non-refusal on an unanswerable case has no gold page and is counted as unsupported. "
              "This measures observable bad grounding/relevance, not semantic hallucination in general. True factual hallucination rate is not established by this tiny benchmark; manual semantic review is necessary.",
              "- Refusal accuracy: matches expected refusal status; negative refusal recall: fraction of negative cases correctly refused.",
              "- Mean, median and p95 latency are measured backend milliseconds (external hardware not tested).",
              "", "## Discussion", "",
              "Neural retrieval is the important portfolio comparison: the full 20-case run uses real Sentence Transformers, FAISS, BM25 and cross-encoder inference while using a fixed quotation generator to isolate ranking behavior. "
              "The smaller Qwen run separately measures actual local generative inference, including NLI. Do not compare case subsets as though they were identical test populations.", "",
              "The synthetic corpus is small, so recall may saturate. In extractive runs, a topical quotation can be irrelevant to the question (e.g., a purchase return period when asked for purchase price); exact citation does not prove answer correctness. "
              "Lower false-positive rates need calibrated answerability checks, richer independent data, and human claim review. Reranking adds CPU compute but may improve first relevant page rank. "
              "Results are development metrics and cannot establish expected performance on arbitrary user PDFs.", "",
              "## Reproduce", "", "\x60\x60\x60bash",
              "python -m scripts.make_samples",
              "python -m evaluation.benchmark --profile offline --output evaluation/results_offline.json",
              "python -m evaluation.benchmark --profile standard --extractive --output evaluation/results_neural_extractive.json",
              "# With Ollama running and Qwen pulled:",
              "python -m evaluation.benchmark --profile standard --ids q01 q05 q13 q15 q16 q18 --output evaluation/results_qwen_rerun.json",
              "python -m evaluation.report", "\x60\x60\x60", "",
              "Omit --ids for a full 20-case Qwen run (slower). The benchmark checkpoints completed cases to JSON and marks completion only after both modes finish.", ""]
    (ROOT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    main()
