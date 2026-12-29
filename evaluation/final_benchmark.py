"""Evaluate frozen DocuMind v1.3 on the fresh 100-question synthetic corpus.

Reuses the strict page/answer/citation scoring of the existing development
benchmark. Does not change the application or expose labels to its RAG pipeline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

from documind.config import Settings
from documind.service import DocuMind
from evaluation.final_corpus.validate import load
from evaluation.holdout_benchmark import evaluate_case, summarize, save

ROOT=Path(__file__).resolve().parent
CORPUS=ROOT/"final_corpus"
PROJECT=ROOT.parent

def frozen_source():
    manifest=json.loads((CORPUS/"frozen_code.json").read_text())
    current={}
    for name in manifest["files"]:
        path=PROJECT/name
        current[name]=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    mismatched=[name for name,digest in manifest["files"].items() if current[name]!=digest]
    return manifest,current,mismatched

def run(args):
    cases,manifest=load()
    expected,current,mismatched=frozen_source()
    if mismatched and not args.allow_code_drift:
        raise SystemExit("Frozen v1.3 source mismatch: "+", ".join(mismatched)+
                         ". Restore v1.3 or use --allow-code-drift to label a different implementation.")
    if args.ids:
        if not set(args.ids)<={c["id"] for c in cases}:
            raise ValueError("Unknown case ID")
        cases=[c for c in cases if c["id"] in args.ids]
    modes=("semantic","hybrid") if args.mode=="both" else (args.mode,)
    with tempfile.TemporaryDirectory(prefix="documind-final-") as temp:
        settings=Settings(profile=args.profile,data_dir=Path(temp),top_k=args.k,
                          candidate_k=max(args.k,20),ocr_enabled=True,
                          ocr_language="eng",table_extraction=True)
        engine=DocuMind(settings)
        # Index every PDF for every experiment. Scope only explicitly
        # selected documents, never the answer labels or gold passages.
        docs={}
        started=time.perf_counter()
        for path in sorted((CORPUS/"pdfs").glob("*.pdf")):
            doc,_=engine.ingest(path.name,path.read_bytes())
            docs[path.name]=doc.id
        report={"app_version":expected["app_version"] if not mismatched else "modified",
                "frozen_source_matches":not mismatched,"source_mismatches":mismatched,
                "source_sha256":current,
                "dataset_version":manifest["version"],
                "dataset_sha256":manifest["files"]["dataset.json"],
                "manifest_sha256":hashlib.sha256((CORPUS/"manifest.json").read_bytes()).hexdigest(),
                "profile":args.profile,"extractive_override":args.extractive,"k":args.k,
                "platform":platform.platform(),"python":platform.python_version(),
                "documents":len(docs),"chunks":len(engine.store.chunks),
                "indexing_ms":round((time.perf_counter()-started)*1000,2),
                "configuration":{
                    "embedding":engine.embedder.signature,
                    "reranker":settings.reranker_model if args.profile=="standard" else "lexical coverage",
                    "generator":settings.ollama_model if args.profile=="standard" and not args.extractive else "exact quotation",
                    "answer_strategy":"question-conditioned literal span verification" if args.profile=="standard" and not args.extractive else "extractive",
                    **settings.model_dump(exclude={"data_dir","ollama_url"},mode="json")
                },
                "full_dataset":len(cases)==100,"case_ids":[c["id"] for c in cases],
                "mode_schedule":"alternate semantic-first and hybrid-first by case" if len(modes)==2 else modes[0],
                "complete":False,"results":{}}
        # Non-scored warm-up query. Its answer is not one of the dataset questions.
        for mode in modes:
            engine.ask("What fault was noted during the Aster workshop intake?",
                       document_ids=[docs["Aster_Bench_Record.pdf"]],mode=mode,extractive=args.extractive)
        rows={mode:[] for mode in modes}
        for i,case in enumerate(cases):
            order=modes if i%2==0 else modes[::-1]
            for mode in order:
                ids=[docs[n] for n in case["documents"]] if case["documents"] else None
                row=evaluate_case(engine,case,ids,mode,args.extractive,args.k)
                rows[mode].append(row)
                report["results"][mode]={"metrics":summarize(rows[mode]),"cases":rows[mode]}
                save(args.output,report)
                print(f"{mode:8s} {case['id']} {case['category']:12s} {'PASS' if row['correct'] else 'FAIL'} {row['latency_ms']:8.2f} ms",flush=True)
        report["complete"]=True
        save(args.output,report)
        return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["standard","offline"],default="standard")
    p.add_argument("--extractive",action="store_true")
    p.add_argument("--mode",choices=["semantic","hybrid","both"],default="both")
    p.add_argument("--k",type=int,default=3)
    p.add_argument("--ids",nargs="+",help="Diagnostic only; not a complete test result")
    p.add_argument("--allow-code-drift",action="store_true")
    p.add_argument("--output",type=Path,default=CORPUS/"results.json")
    args=p.parse_args()
    if not 2<=args.k<=12:
        p.error("k must be 2 through 12")
    if args.output.exists():
        p.error("Choose a new output filename; existing benchmark results are preserved")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    report=run(args)
    print(json.dumps({mode:r["metrics"] for mode,r in report["results"].items()},indent=2))

if __name__=="__main__":
    main()
