"""Validate checksums, schema, full PDF extraction, gold evidence and OCR/table coverage."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXPECTED={"factual":22,"paraphrase":20,"table":10,"ocr":8,
          "comparison":10,"followup":10,"unanswerable":20}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load():
    manifest=json.loads((ROOT/"manifest.json").read_text(encoding="utf-8"))
    inventory={"dataset.json",*(str(p.relative_to(ROOT)) for p in (ROOT/"pdfs").glob("*.pdf"))}
    if len(inventory)!=41 or set(manifest["files"])!=inventory:
        raise ValueError("Unexpected PDF inventory")
    for name,digest in manifest["files"].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f"Frozen file changed: {name}")
    cases=json.loads((ROOT/"dataset.json").read_text(encoding="utf-8"))
    if Counter(c["category"] for c in cases)!=EXPECTED:
        raise ValueError("Unexpected case distribution")
    if len(cases)!=100 or len({c["id"] for c in cases})!=100 or len({c["question"] for c in cases})!=100:
        raise ValueError("Duplicate or missing case")
    valid_names={Path(x).name for x in inventory if x.startswith("pdfs/")}
    for c in cases:
        gold=set(map(tuple,c["gold_pages"]))
        ev={(e["document"],e["page"]) for e in c["gold_evidence"]}
        if gold!=ev or bool(gold)!=bool(c["answer_groups"]) or c["refuse"]!= (not bool(gold)):
            raise ValueError(f"Inconsistent gold labels: {c['id']}")
        if any(name not in valid_names or page not in (1,2) for name,page in gold):
            raise ValueError(f"Invalid source page: {c['id']}")
        if not set(c["documents"])<=valid_names or (c["documents"] and not {name for name,_ in gold}<=set(c["documents"])):
            raise ValueError(f"Invalid document scope: {c['id']}")
        if c["refuse"]!=(c["category"]=="unanswerable") or c["compare"]!=(c["category"]=="comparison"):
            raise ValueError(f"Invalid case flags: {c['id']}")
        if c["compare"] and (len(gold)!=2 or len(c["documents"])!=2 or len(c["answer_groups"])!=2):
            raise ValueError(f"Invalid comparison label: {c['id']}")
        if bool(c["history"])!=(c["category"]=="followup"):
            raise ValueError(f"Invalid conversation history: {c['id']}")
        if c["category"]=="ocr" and not {name for name,_ in gold}<=set(manifest["scanned_documents"]):
            raise ValueError(f"Invalid OCR reference: {c['id']}")
        if c["category"]=="table" and not {name for name,_ in gold}<=set(manifest["table_documents"]):
            raise ValueError(f"Invalid table reference: {c['id']}")
        if c["refuse"] and not c["note"]:
            raise ValueError(f"Missing annotation rationale: {c['id']}")
        if any(not group or not all(isinstance(a,str) and a.strip() for a in group) for group in c["answer_groups"]):
            raise ValueError(f"Invalid answer alternatives: {c['id']}")
    return cases,manifest

def validate():
    import pymupdf
    from documind.config import Settings
    from documind.pdf import extract_pdf
    from documind.verification import locate_quote
    from evaluation.holdout_benchmark import facts_match
    cases,manifest=load()
    settings=Settings(profile="offline",ocr_enabled=True,ocr_language="eng",table_extraction=True)
    extracted={}
    ocr_count=table_count=page_count=0
    for path in sorted((ROOT/"pdfs").glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            if len(pdf)!=2:
                raise ValueError(f"Unexpected page count: {path.name}")
            if path.name in manifest["scanned_documents"] and any(p.get_text().strip() or not p.get_images() for p in pdf):
                raise ValueError(f"Not an image-only scan: {path.name}")
        doc,pages=extract_pdf(path.read_bytes(),path.name,settings)
        for p in pages:
            if not p.text.strip():
                raise ValueError(f"Empty extracted page: {path.name} {p.number}")
            extracted[(doc.name,p.number)]=p.text
        page_count+=len(pages)
        ocr_count+=sum(p.method=="ocr" for p in pages)
        table_count+=sum(p.tables for p in pages)
    if (page_count,ocr_count,table_count)!=(80,16,10):
        raise ValueError(f"Expected 80 pages, 16 OCR pages, 10 tables; got {page_count}, {ocr_count}, {table_count}")
    errors=[]
    ref_count=0
    for c in cases:
        gold=[]
        for e in c["gold_evidence"]:
            ref_count+=1
            text=extracted[(e["document"],e["page"])]
            if locate_quote(text,e["quote"]) is None:
                errors.append(f"{c['id']} {e['document']} p{e['page']}: missing quote {e['quote']!r}")
            gold.append(e["quote"])
        if not c["refuse"] and not facts_match(" ".join(gold),c["answer_groups"]):
            errors.append(f"{c['id']}: answer string missing from gold quote")
        if c["compare"] and any(not facts_match(e["quote"],[g]) for e,g in zip(c["gold_evidence"],c["answer_groups"])):
            errors.append(f"{c['id']}: comparison labels transposed")
    if errors:
        raise ValueError("\n".join(errors))
    result={"dataset":manifest["version"],"documents":40,"pages":page_count,
            "questions":len(cases),"answerable":80,"unanswerable":20,
            "categories":EXPECTED,"ocr_pages":ocr_count,"tables":table_count,
            "gold_passages_validated":ref_count,
            "checksum_validation":"PASS","quote_and_answer_label_validation":"PASS"}
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    validate()
