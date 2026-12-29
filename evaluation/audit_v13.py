"""Audit evidence shortlist recall on recorded retrieval pages; no Ollama.

Gold labels are used ONLY to score the resulting shortlist. The production
question policy receives the question, source scope and retrieved text alone.
This is a development diagnostic, not an end-to-end accuracy measurement.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from documind.answering import VerifiedAnswerGenerator
from documind.config import Settings
from documind.models import Reranker
from documind.pdf import chunk_pages, extract_pdf
from documind.question_policy import Question
from documind.types import Hit
from evaluation.holdout.validate import load
from evaluation.holdout_benchmark import facts_match, contains

ROOT = Path(__file__).resolve().parent / "holdout"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--mode",choices=["semantic","hybrid"],default="hybrid")
    parser.add_argument("--lexical-shortlist",action="store_true")
    args=parser.parse_args()
    report=json.loads(args.input.read_text())
    cases,manifest=load()
    assert report["dataset_sha256"]==manifest["files"]["dataset.json"],"Mismatch in frozen dataset"
    records={c["id"]:c for c in report["results"][args.mode]["cases"]}
    settings=Settings(profile="standard",top_k=report["k"])
    gen=VerifiedAnswerGenerator(settings,None if args.lexical_shortlist else Reranker(settings))
    pages=defaultdict(list)
    for path in sorted((ROOT/"pdfs").glob("*.pdf")):
        doc,pp=extract_pdf(path.read_bytes(),path.name,settings)
        for chunk in chunk_pages(doc,pp,settings):
            pages[(path.name,chunk.page)].append(chunk)
    results=[]
    for case in cases:
        rec=records[case["id"]]
        hits=[Hit(c,0,0,0) for p in rec["retrieved_pages"] for c in pages[tuple(p)]]
        scopes=[[h for h in hits if h.chunk.document_name==name] for name in case["documents"]] if case["compare"] else [hits]
        candidates=[]; trace=[]
        for scope in scopes:
            if not scope:
                continue
            question=rec["resolved_question"]
            if case["compare"]:
                question+=f"\nAnswer for the document {scope[0].chunk.document_name} only."
            gen.last_trace=[]
            candidates.extend(gen.candidates(Question.parse(question),scope))
            trace.extend(gen.last_trace)
        gold=set(map(tuple,case["gold_pages"]))
        available=[c for c in candidates if (c.hit.chunk.document_name,c.hit.chunk.page) in gold]
        candidate_pages={(c.hit.chunk.document_name,c.hit.chunk.page) for c in candidates}
        useful=" ".join(c.unit.quote for c in available)
        contains_gold=bool(gold) and gold<=candidate_pages and facts_match(useful,case["answer_groups"])
        if case["compare"] and contains_gold:
            contains_gold=all(any(facts_match(c.unit.quote,[group]) and
                (c.hit.chunk.document_name,c.hit.chunk.page)==(e["document"],e["page"])
                for c in available) for group,e in zip(case["answer_groups"],case["gold_evidence"]))
        row={"id":case["id"],"category":case["category"],"answerable":not case["refuse"],
             "gold_answer_and_pages_retained":contains_gold if not case["refuse"] else None,
             "empty_shortlist":not candidates,"candidate_count":len(candidates),"trace":trace,
             "candidates":[{"quote":c.unit.quote,"source":c.hit.chunk.document_name,"page":c.hit.chunk.page,
                            "score":c.score,"field_overlap":c.focus,"table_cell":c.cell} for c in candidates]}
        results.append(row)
        print(row["id"],"RETAINED" if contains_gold else ("EMPTY" if not candidates else "CANDIDATES"),len(candidates),flush=True)
    positives=[r for r in results if r["answerable"]]
    negatives=[r for r in results if not r["answerable"]]
    result={"kind":"recorded-page evidence shortlist audit (not answer accuracy)","mode":args.mode,
            "shortlist":"lexical" if args.lexical_shortlist else "neural","complete":True,
            "answerable_count":len(positives),"gold_answer_and_pages_retained_count":sum(r["gold_answer_and_pages_retained"] for r in positives),
            "unanswerable_count":len(negatives),"unanswerable_empty_shortlist_count":sum(r["empty_shortlist"] for r in negatives),
            "cases":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))

if __name__=="__main__":
    main()
