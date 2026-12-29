"""Separate holdout evaluation; does not modify the original development dataset.

Run from DocuMind: python -m evaluation.holdout_benchmark --profile standard
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import re
import tempfile
import time
import unicodedata

from documind.config import Settings
from documind.service import DocuMind
from documind.verification import locate_quote
from evaluation.benchmark import metrics
from evaluation.holdout.validate import load

ROOT = Path(__file__).resolve().parent / "holdout"

def normalized(text):
    # Preserve signs and decimal punctuation; normalize typographic hyphens and whitespace.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[‐‑‒–—]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)\s*%", "%", text)
    return " ".join(text.split())

def contains(text, phrase):
    # Avoid accepting e.g. 37 inside 137, 40 Hz inside 140 Hz.
    return bool(re.search(r"(?<!\w)" + re.escape(normalized(phrase)) + r"(?!\w)", normalized(text)))

def facts_match(text, groups):
    return all(any(contains(text, phrase) for phrase in alternatives) for alternatives in groups)

def evaluate_case(engine, case, ids, mode, extractive, k):
    # DocuMind v1.1 accepts prior user questions (not assistant answers).
    history = [turn["content"] for turn in case.get("history", []) if turn["role"] == "user"] or None
    answer = engine.ask(case["question"], mode=mode, document_ids=ids,
                        compare=case["compare"], history=history, extractive=extractive)
    gold = set(map(tuple, case["gold_pages"]))
    retrieved = list(dict.fromkeys((h.chunk.document_name,h.chunk.page) for h in answer.retrieved))[:k]
    relevant = set(retrieved) & gold
    citations = [c for claim in answer.claims for c in claim.citations]
    actual_pages = {(c.document_name,c.page) for c in citations}
    def literal(c):
        return locate_quote(engine.store.page(c.document_id,c.page).text,c.quote) is not None
    good = sum((c.document_name,c.page) in gold for c in citations)
    literal_count = sum(literal(c) for c in citations)
    supported = sum(bool(claim.citations) and all(
        (c.document_name,c.page) in gold and literal(c) for c in claim.citations
    ) for claim in answer.claims)
    # Check the response, not retrieval text; only literal page citations count.
    # Source-bound comparison check: each value must occur in a delivered claim
    # tied to its corresponding document, rather than just somewhere in the answer.
    # A joint claim can still transpose values; human review remains necessary.
    fact_ok = facts_match(answer.answer, case["answer_groups"])
    comparison_ok = True
    if case["compare"]:
        for group, evidence in zip(case["answer_groups"], case["gold_evidence"]):
            comparison_ok &= any(
                facts_match(claim.text,[group]) and any(
                    (c.document_name,c.page)==(evidence["document"],evidence["page"])
                    and facts_match(c.quote,[group]) and literal(c)
                    for c in claim.citations
                ) for claim in answer.claims
            )
    forbidden_ok = not any(contains(answer.answer, v) for v in case["forbidden_phrases"])
    page_ok = actual_pages == gold and literal_count == len(citations)
    if case["refuse"]:
        correct = answer.refused and not answer.claims
    else:
        correct = not answer.refused and fact_ok and comparison_ok and forbidden_ok and page_ok
    return {
        "id":case["id"],"category":case["category"],"question":case["question"],
        "resolved_question":answer.resolved_question,"expected_answer_groups":case["answer_groups"],
        "gold_pages":case["gold_pages"],"gold_evidence":case["gold_evidence"],"note":case["note"],
        "retrieved_pages":retrieved,"hit":bool(relevant),
        "recall":len(relevant)/len(gold) if gold else 0,
        "rr":next((1/i for i,p in enumerate(retrieved,1) if p in gold),0),
        "correct":bool(correct),"facts_match":bool(fact_ok and comparison_ok and forbidden_ok) if gold else None,
        "all_gold_pages_cited":gold <= actual_pages if gold else None,
        "refusal_correct":answer.refused == case["refuse"],"refused":answer.refused,
        "answer":answer.answer,"claims":len(answer.claims),"withheld":len(answer.rejected_claims),
        "unsupported_claims":len(answer.claims)-supported,
        "citations":len(citations),"correct_citations":good,"literal_citations":literal_count,
        "citation_pages":sorted(actual_pages),"latency_ms":answer.latency_ms,
        "claim_details":[asdict(c) for c in answer.claims],
        "rejected_details":[asdict(c) for c in answer.rejected_claims],
        "generation_trace": answer.generation_trace,
    }

def summarize(rows):
    result = metrics(rows)
    answerable = [r for r in rows if r["gold_pages"]]
    result["all_gold_pages_cited_rate"] = round(sum(r["all_gold_pages_cited"] for r in answerable)/len(answerable),4) if answerable else None
    result["by_category"] = {}
    for category in sorted({r["category"] for r in rows}):
        subset = [r for r in rows if r["category"] == category]
        result["by_category"][category] = {"questions":len(subset),"passed":sum(r["correct"] for r in subset),
                                           "accuracy":round(sum(r["correct"] for r in subset)/len(subset),4)}
    return result

def save(path, report):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def run(args):
    cases, manifest = load()
    if args.ids:
        if not set(args.ids) <= {c["id"] for c in cases}:
            raise ValueError("Unknown holdout case ID")
        cases = [c for c in cases if c["id"] in args.ids]
    modes = ("semantic","hybrid") if args.mode == "both" else (args.mode,)
    with tempfile.TemporaryDirectory(prefix="documind-holdout-") as temp:
        settings = Settings(profile=args.profile,data_dir=Path(temp),top_k=args.k,candidate_k=max(args.k,20),
                            ocr_enabled=True,ocr_language="eng",table_extraction=True)
        engine = DocuMind(settings)
        start = time.perf_counter()
        docs = {}
        for path in sorted((ROOT/"pdfs").glob("*.pdf")):
            doc, _ = engine.ingest(path.name,path.read_bytes())
            docs[path.name] = doc.id
        report = {"app_version":"1.3.0","dataset_version":manifest["version"],"dataset_sha256":manifest["files"]["dataset.json"],
                  "profile":args.profile,"extractive_override":args.extractive,"k":args.k,
                  "platform":platform.platform(),"python":platform.python_version(),
                  "indexing_ms":round((time.perf_counter()-start)*1000,2),"documents":len(docs),
                  "chunks":len(engine.store.chunks),"configuration":{
                      "embedding":engine.embedder.signature,"reranker":settings.reranker_model if args.profile=="standard" else "lexical coverage",
                      "generator":settings.ollama_model if args.profile=="standard" and not args.extractive else "exact quotation",
                      "answer_strategy":"question-conditioned literal span verification" if args.profile=="standard" and not args.extractive else "extractive",
                      "evidence_relevance_threshold":settings.evidence_relevance_threshold,
                      "evidence_top_n":settings.evidence_top_n,
                      "answer_reader_top_n":settings.answer_reader_top_n,
                      "answer_check_attempts":settings.answer_check_attempts,
                      "threads":settings.cpu_threads,"chunk_words":settings.chunk_words,"overlap_words":settings.overlap_words,
                      "semantic_threshold":settings.semantic_threshold,"reranker_threshold":settings.reranker_threshold,
                      "lexical_threshold":settings.lexical_threshold,"entailment_threshold":settings.entailment_threshold},
                  "case_ids":[c["id"] for c in cases],"complete":False,"results":{}}
        # Warm both modes on a non-evaluated, answerable question. Do not use any gold answer in the prompt.
        for mode in modes:
            engine.ask("What type of task submission response does the Quill guide describe?",mode=mode,extractive=args.extractive)
        for mode in modes:
            rows = []
            for case in cases:
                ids = [docs[n] for n in case["documents"]] if case.get("documents") else None
                row = evaluate_case(engine,case,ids,mode,args.extractive,args.k)
                rows.append(row)
                report["results"][mode] = {"metrics":summarize(rows),"cases":rows}
                save(args.output,report)
                print(f"{mode:8s} {case['id']} {case['category']:12s} {'PASS' if row['correct'] else 'FAIL'} {row['latency_ms']:8.2f} ms",flush=True)
        report["complete"] = True
        save(args.output,report)
        return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=["standard","offline"],default="standard")
    parser.add_argument("--extractive",action="store_true",help="Use deterministic extraction instead of Qwen generation")
    parser.add_argument("--mode",choices=["semantic","hybrid","both"],default="both")
    parser.add_argument("--ids",nargs="+",help="Optional subset for debugging; not a full holdout score")
    parser.add_argument("--k",type=int,default=3)
    parser.add_argument("--output",type=Path,default=ROOT/"results.json")
    args = parser.parse_args()
    if not 2 <= args.k <= 12:
        parser.error("k must be 2 through 12")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    report=run(args)
    print(json.dumps({m:r["metrics"] for m,r in report["results"].items()},indent=2))

if __name__ == "__main__":
    main()
