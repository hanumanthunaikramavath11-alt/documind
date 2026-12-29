"""Reproducible, labeled page-level evaluation. No external paid judges."""
import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from dataclasses import asdict

from documind.config import Settings
from documind.service import DocuMind
from documind.verification import locate_quote

ROOT = Path(__file__).resolve().parents[1]


def metrics(rows):
    answerable = [r for r in rows if r["gold_pages"]]
    citations = sum(r["citations"] for r in rows)
    claims = sum(r["claims"] for r in rows)
    latencies = sorted(r["latency_ms"] for r in rows)
    rate = lambda a, b: round(a / b, 4) if b else None
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "negative_questions": len(rows) - len(answerable),
        "retrieval_accuracy_hit_at_k": rate(sum(r["hit"] for r in answerable), len(answerable)),
        "recall_at_k": rate(sum(r["recall"] for r in answerable), len(answerable)),
        "mrr_at_k": rate(sum(r["rr"] for r in answerable), len(answerable)),
        "answer_correctness": rate(sum(r["correct"] for r in rows), len(rows)),
        "answerable_correctness": rate(sum(r["correct"] for r in answerable), len(answerable)),
        "citation_accuracy_precision": rate(sum(r["correct_citations"] for r in rows), citations),
        "citation_quote_accuracy": rate(sum(r["literal_citations"] for r in rows), citations),
        "unsupported_claim_rate_proxy": rate(sum(r["unsupported_claims"] for r in rows), claims),
        "refusal_accuracy": rate(sum(r["refusal_correct"] for r in rows), len(rows)),
        "negative_refusal_recall": rate(sum(r["refusal_correct"] for r in rows if not r["gold_pages"]), len(rows)-len(answerable)),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(latencies[max(0, __import__("math").ceil(.95 * len(latencies))-1)], 2),
        "delivered_claims": claims, "citations": citations,
        "withheld_claims": sum(r["withheld"] for r in rows),
    }


def run(profile: str, extractive: bool, k: int, case_ids: list[str] | None = None, checkpoint: Path | None = None):
    dataset = json.loads((ROOT / "evaluation/dataset.json").read_text())
    if case_ids:
        dataset = [item for item in dataset if item["id"] in case_ids]
        if len(dataset) != len(set(case_ids)):
            raise ValueError("Unknown case ID")
    with tempfile.TemporaryDirectory(prefix="documind-eval-") as temp:
        settings = Settings(profile=profile, data_dir=Path(temp), top_k=k, candidate_k=max(k, 20))
        engine = DocuMind(settings)
        start = time.perf_counter()
        docs = {}
        for path in sorted((ROOT / "sample_data").glob("*.pdf")):
            doc, _ = engine.ingest(path.name, path.read_bytes())
            docs[path.name] = doc.id
        indexing_ms = round((time.perf_counter() - start) * 1000, 2)
        results = {}
        report = {"app_version": "1.3.0", "profile": profile, "extractive_override": extractive, "k": k,
                  "platform": platform.platform(), "python": platform.python_version(),
                  "indexing_ms": indexing_ms, "documents": len(docs), "chunks": len(engine.store.chunks),
                  "configuration": {"embedding": engine.embedder.signature,
                    "reranker": settings.reranker_model if profile == "standard" else "lexical coverage",
                    "generator": settings.ollama_model if profile == "standard" and not extractive else "exact quotation",
                    "answer_strategy": "question-conditioned literal span verification" if profile == "standard" and not extractive else "extractive",
                    "evidence_relevance_threshold": settings.evidence_relevance_threshold,
                    "evidence_top_n": settings.evidence_top_n,
                    "answer_reader_top_n": settings.answer_reader_top_n,
                    "answer_check_attempts": settings.answer_check_attempts,
                    "threads": settings.cpu_threads},
                  "case_ids": [case["id"] for case in dataset], "complete": False, "results": results}
        # Warm inference outside reported per-query latency; cold index time reported separately.
        engine.ask(dataset[0]["question"], extractive=extractive)
        for mode in ("semantic", "hybrid"):
            rows = []
            for case in dataset:
                ids = [docs[n] for n in case["documents"]] if "documents" in case else None
                answer = engine.ask(case["question"], mode=mode, document_ids=ids,
                                    compare=case["compare"], history=case.get("history"), extractive=extractive)
                gold = set(map(tuple, case["gold_pages"]))
                retrieved = list(dict.fromkeys((h.chunk.document_name, h.chunk.page) for h in answer.retrieved))
                retrieved = retrieved[:k]
                relevant = set(retrieved) & gold
                rr = next((1/i for i, p in enumerate(retrieved, 1) if p in gold), 0)
                citations = [c for claim in answer.claims for c in claim.citations]
                cp = {(c.document_name, c.page) for c in citations}
                # Independent gold-page check: not a model's self-judgment.
                good = sum((c.document_name, c.page) in gold for c in citations)
                literal = sum(locate_quote(engine.store.page(c.document_id, c.page).text, c.quote) is not None
                              for c in citations)
                supported_by_gold = sum(bool(claim.citations) and all(
                    (c.document_name, c.page) in gold and locate_quote(engine.store.page(c.document_id, c.page).text, c.quote)
                    is not None for c in claim.citations) for claim in answer.claims)
                # Proxy: bad page/quote or a non-refusal on a deliberately unanswerable question.
                # It does not prove semantic entailment; use manual claim review for true hallucination.
                correct = answer.refused if case["refuse"] else (
                    not answer.refused and all(v.casefold() in answer.answer.casefold() for v in case["expected"])
                    and gold <= cp and cp <= gold)
                row = {"id": case["id"], "question": case["question"], "gold_pages": case["gold_pages"],
                       "retrieved_pages": retrieved, "hit": bool(relevant),
                       "recall": len(relevant)/len(gold) if gold else 0, "rr": rr,
                       "correct": bool(correct), "refusal_correct": answer.refused == case["refuse"],
                       "refused": answer.refused, "answer": answer.answer, "claims": len(answer.claims),
                       "withheld": len(answer.rejected_claims), "unsupported_claims": len(answer.claims)-supported_by_gold,
                       "citations": len(citations), "correct_citations": good, "literal_citations": literal,
                       "citation_pages": sorted(cp), "latency_ms": answer.latency_ms,
                       "claim_details": [asdict(c) for c in answer.claims],
                       "rejected_details": [asdict(c) for c in answer.rejected_claims],
                       "generation_trace": answer.generation_trace}
                rows.append(row)
                if checkpoint:
                    results[mode] = {"metrics": metrics(rows), "cases": rows}
                    checkpoint.write_text(json.dumps(report, indent=2) + "\n")
                print(f"{mode:8s} {case['id']} {'PASS' if correct else 'FAIL'} {answer.latency_ms:8.2f} ms", flush=True)
            results[mode] = {"metrics": metrics(rows), "cases": rows}
        report["complete"] = True
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["offline", "standard"], default="offline")
    parser.add_argument("--extractive", action="store_true", help="Use real neural retrieval with deterministic quotation generation")
    parser.add_argument("--ids", nargs="+", help="Optional explicit subset of labeled case IDs")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT/"evaluation/results.json")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("k must be at least 2 for comparison cases")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = run(args.profile, args.extractive, args.k, args.ids, args.output)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({mode: entry["metrics"] for mode, entry in report["results"].items()}, indent=2))
