"""Re-evaluate generation on recorded retrieved pages, without rerunning retrieval.

For diagnosis only; this is NOT a full RAG benchmark. The optional lexical
shortlist is an explicitly labeled alternative when neural weights are absent.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from collections import defaultdict

from documind.config import Settings
from documind.pdf import extract_pdf, chunk_pages
from documind.models import Reranker, Entailment
from documind.answering import VerifiedAnswerGenerator
from documind.verification import Verifier
from documind.types import Hit
from evaluation.holdout_benchmark import facts_match, contains
from evaluation.holdout.validate import load

ROOT = Path(__file__).resolve().parent / "holdout"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["semantic", "hybrid"], default="hybrid")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--lexical-shortlist", action="store_true")
    args = parser.parse_args()
    previous = json.loads(args.input.read_text())
    cases, manifest = load()
    if previous["dataset_sha256"] != manifest["files"]["dataset.json"]:
        raise ValueError("Input benchmark is not for this dataset")
    records = {r["id"]: r for r in previous["results"][args.mode]["cases"]}
    settings = Settings(profile="standard", top_k=previous["k"])
    # Page extraction only. The input retrieval trace determines the candidate pool.
    page_chunks = defaultdict(list)
    for path in sorted((ROOT/"pdfs").glob("*.pdf")):
        doc, pages = extract_pdf(path.read_bytes(), path.name, settings)
        for chunk in chunk_pages(doc,pages,settings):
            page_chunks[(path.name, chunk.page)].append(chunk)
    gen = VerifiedAnswerGenerator(settings, None if args.lexical_shortlist else Reranker(settings))
    verifier = Verifier(settings, Entailment(settings))
    rows = []
    for case in cases:
        if args.ids and case["id"] not in args.ids:
            continue
        old = records[case["id"]]
        hits = [Hit(chunk, 0, 0, 0) for p in old["retrieved_pages"]
                for chunk in page_chunks[tuple(p)]]
        if not hits:
            raise ValueError(f"No recorded retrieved pages for {case['id']}")
        scopes = [hits]
        if case["compare"]:
            scopes = [[h for h in hits if h.chunk.document_name == name] for name in case["documents"]]
        accepted = []
        trace = []
        for scope in scopes:
            if not scope:
                break
            question = old["resolved_question"]
            if case["compare"]:
                question += f"\nAnswer for the document {scope[0].chunk.document_name} only."
            claims = gen.generate(question, scope)
            trace.extend(gen.last_trace)
            for claim in claims:
                verified = verifier.verify(claim, scope)
                if verified.status == "supported":
                    accepted.append(verified)
        pages = {(c.document_name,c.page) for v in accepted for c in v.citations}
        if case["compare"] and not set(case["documents"]) <= {name for name,_ in pages}:
            accepted, pages = [], set()
        gold = set(map(tuple,case["gold_pages"]))
        answer = " ".join(v.text for v in accepted)
        correct = (not accepted if case["refuse"] else
                   bool(accepted) and pages == gold and facts_match(answer, case["answer_groups"])
                   and not any(contains(answer, f) for f in case["forbidden_phrases"]))
        if case["compare"] and correct:
            correct = all(any(facts_match(v.text,[group]) and any(
                c.document_name == e["document"] and c.page == e["page"]
                for c in v.citations) for v in accepted)
                for group,e in zip(case["answer_groups"],case["gold_evidence"]))
        row = {"id":case["id"],"category":case["category"],"before_correct":old["correct"],
               "correct":bool(correct),"answer":answer,"refused":not accepted,
               "source_pages":sorted(pages),"claims":[asdict(v) for v in accepted],"generation_trace":trace}
        rows.append(row)
        print(case["id"],"PASS" if correct else "FAIL",answer[:120],flush=True)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({"kind":"v1.3 recorded-page generation replay",
            "mode":args.mode,"shortlist":"lexical" if args.lexical_shortlist else "neural",
            "complete":False,"cases":rows},indent=2))
    args.output.write_text(json.dumps({"kind":"v1.3 recorded-page generation replay",
        "mode":args.mode,"shortlist":"lexical" if args.lexical_shortlist else "neural",
        "complete":True,"cases":rows},indent=2))
    print("Before:",sum(r["before_correct"] for r in rows),"/",len(rows),
          "After:",sum(r["correct"] for r in rows),"/",len(rows),flush=True)

if __name__ == "__main__":
    main()
