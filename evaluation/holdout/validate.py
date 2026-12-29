"""Integrity and label validation for the frozen dataset (no LLM required)."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {"factual": 16, "paraphrase": 8, "table": 3, "ocr": 3,
            "comparison": 6, "followup": 4, "unanswerable": 10}

def load():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = {"dataset.json", *(str(p.relative_to(ROOT)) for p in (ROOT/"pdfs").glob("*.pdf"))}
    if set(manifest["files"]) != files or len(files) != 11:
        raise ValueError("Dataset PDF inventory differs from frozen manifest.")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {name}")
    cases = json.loads((ROOT/"dataset.json").read_text())
    if Counter(c["category"] for c in cases) != EXPECTED or len({c["id"] for c in cases}) != 50:
        raise ValueError("Invalid question distribution or duplicate IDs.")
    if len({c["question"] for c in cases}) != 50:
        raise ValueError("Duplicate questions.")
    for c in cases:
        gold = set(map(tuple, c["gold_pages"]))
        evidence = {(e["document"], e["page"]) for e in c["gold_evidence"]}
        if gold != evidence or not (bool(gold) == bool(c["answer_groups"]) == (not c["refuse"])):
            raise ValueError(f"Inconsistent gold labels: {c['id']}")
        if c["compare"] != (c["category"] == "comparison"):
            raise ValueError(f"Invalid compare flag: {c['id']}")
        if c["compare"] and len({p[0] for p in gold}) < 2:
            raise ValueError(f"Comparison must cite both documents: {c['id']}")
        if any("pdfs/" + name not in files or not 1 <= p <= 3 for name,p in gold):
            raise ValueError(f"Invalid labeled page: {c['id']}")
        if c.get("documents") and not {name for name,_ in gold} <= set(c["documents"]):
            raise ValueError(f"Gold outside selected docs: {c['id']}")
        if bool(c.get("history")) != (c["category"] == "followup"):
            raise ValueError(f"Invalid history: {c['id']}")
    return cases, manifest

def validate():
    import pymupdf
    from documind.config import Settings
    from documind.pdf import extract_pdf
    from documind.verification import locate_quote
    cases, manifest = load()
    extracted = {}
    scans = tables = total_pages = 0
    # Use built-in extraction with OCR and tables explicitly enabled regardless of .env.
    settings = Settings(profile="offline", ocr_enabled=True, ocr_language="eng", table_extraction=True)
    for path in sorted((ROOT/"pdfs").glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            if len(pdf) != 3:
                raise ValueError(f"{path.name}: expected 3 pages")
            if path.name == "Orchard_Scan_Log.pdf":
                if any(p.get_text().strip() or not p.get_images() for p in pdf):
                    raise ValueError("Scanned PDF contains an unexpected text layer or no image")
        doc, pages = extract_pdf(path.read_bytes(), path.name, settings)
        total_pages += len(pages)
        scans += sum(p.method == "ocr" for p in pages)
        tables += sum(p.tables for p in pages)
        for page in pages:
            extracted[(doc.name, page.number)] = page.text
    if scans != 3 or tables != 2:
        raise ValueError(f"Expected 3 successfully OCRed pages and 2 tables. Got {scans}, {tables}. Check Tesseract and table support.")
    errors = []
    count = 0
    for c in cases:
        for e in c["gold_evidence"]:
            count += 1
            if locate_quote(extracted[(e["document"], e["page"])], e["quote"]) is None:
                errors.append(f"{c['id']} {e['document']} p{e['page']}: {e['quote']}")
    if errors:
        raise ValueError("Gold passages missing from extracted text:\n" + "\n".join(errors))
    print(json.dumps({"version":manifest["version"],"pdfs":10,"pages":total_pages,
                      "questions":len(cases),"answerable":40,"unanswerable":10,
                      "categories":EXPECTED,"ocr_pages":scans,"tables":tables,
                      "gold_passages_validated":count,"sha256":"PASS","gold_quote_checks":"PASS"},indent=2))

if __name__ == "__main__":
    validate()
