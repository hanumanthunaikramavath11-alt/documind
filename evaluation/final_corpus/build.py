"""Build the frozen synthetic corpus. Optional authoring dependencies: reportlab.
The distributed PDFs and labels are ready to evaluate; do not rebuild for measurement.
"""
from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path
import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfgen import canvas
from .source import DOCS, CASES

ROOT = Path(__file__).resolve().parent
ACCENTS = ("#284D61","#4E6254","#3C5179","#52634B","#654D68",
           "#315E70","#74584A","#3B6262","#655F49","#505A72")

def create_pdf(d, idx):
    buffer = BytesIO()
    cv = canvas.Canvas(buffer,pagesize=letter,invariant=1,pageCompression=1)
    cv.setTitle(d.title)
    cv.setAuthor("DocuMind synthetic evaluation")
    w,h = letter
    color = colors.HexColor(ACCENTS[idx//4])
    title_style = ParagraphStyle("title",fontName="Helvetica-Bold",fontSize=20,leading=25,textColor=color)
    body_style = ParagraphStyle("body",fontName="Helvetica",fontSize=12.5,leading=18,textColor=colors.HexColor("#202B34"))
    for number,(heading,paragraphs) in enumerate(d.pages,1):
        cv.setFillColor(color)
        cv.rect(0,h-9,w,9,fill=1,stroke=0)
        cv.setFont("Helvetica",9)
        cv.drawString(48,h-39,"REFERENCE DOCUMENT  /  SYNTHETIC COLLECTION")
        title = Paragraph(d.title.replace("&","&amp;"),title_style)
        _,th=title.wrap(w-96,100)
        title.drawOn(cv,48,h-59-th)
        y=h-78-th
        cv.setStrokeColor(colors.HexColor("#D8E0E5"))
        cv.line(48,y,w-48,y)
        y-=32
        cv.setFillColor(color)
        cv.setFont("Helvetica-Bold",15)
        cv.drawString(48,y,heading)
        y-=24
        for text in paragraphs:
            p=Paragraph(text.replace("&","&amp;"),body_style)
            _,ph=p.wrap(w-96,400)
            y-=ph
            p.drawOn(cv,48,y)
            y-=20
        if number==2 and d.table:
            ts=Table(d.table,colWidths=[(w-96)/3]*3,rowHeights=[38]*len(d.table))
            ts.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),color),
                ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
                ("FONTSIZE",(0,0),(-1,-1),11.5),
                ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                ("LEFTPADDING",(0,0),(-1,-1),12),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F1F4F6")]),
                ("GRID",(0,0),(-1,-1),0.65,colors.HexColor("#9BAAB3"))
            ]))
            _,height=ts.wrap(w-96,400)
            y-=height
            ts.drawOn(cv,48,y)
        if y<82:
            raise ValueError(f"{d.name} page {number} overflows")
        cv.setStrokeColor(colors.HexColor("#D8E0E5"));cv.line(48,58,w-48,58)
        cv.setFont("Helvetica",8.5);cv.setFillColor(colors.HexColor("#56616B"))
        cv.drawString(48,40,"Fictional scenario for document QA evaluation")
        cv.drawRightString(w-48,40,f"{number} / {len(d.pages)}")
        cv.showPage()
    cv.save()
    raw=buffer.getvalue()
    if not d.scan:
        return raw
    # Image-only pages, not an invisible text layer. The scanner simulation uses
    # 200 DPI grayscale and slight downsampling via JPEG, without random noise.
    with pymupdf.open(stream=raw,filetype="pdf") as original, pymupdf.open() as out:
        for page in original:
            pix=page.get_pixmap(dpi=200,colorspace=pymupdf.csGRAY,alpha=False)
            dest=out.new_page(width=page.rect.width,height=page.rect.height)
            dest.insert_image(dest.rect,stream=pix.tobytes("jpeg",jpg_quality=85))
        out.set_metadata({"title":d.title,"author":"DocuMind synthetic evaluation"})
        return out.tobytes(garbage=4,deflate=True,no_new_id=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    out=ROOT/"pdfs"
    out.mkdir(exist_ok=True)
    if any(out.glob("*.pdf")):
        raise SystemExit("Refusing to replace an existing frozen corpus. Build in a new copy.")
    for i,d in enumerate(DOCS.values()):
        (out/d.name).write_bytes(create_pdf(d,i))
    (ROOT/"dataset.json").write_text(json.dumps(CASES,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    files=[ROOT/"dataset.json",*sorted(out.glob("*.pdf"))]
    manifest={"version":"final-synthetic-1.0","description":"Fresh synthetic evaluation, created after freezing DocuMind v1.3.",
              "documents":len(DOCS),"pages":sum(len(d.pages) for d in DOCS.values()),
              "ocr_pages":sum(len(d.pages) for d in DOCS.values() if d.scan),
              "tables":sum(d.table is not None for d in DOCS.values()),
              "questions":len(CASES),"categories":dict(Counter(c["category"] for c in CASES)),
              "scanned_documents":sorted(d.name for d in DOCS.values() if d.scan),
              "table_documents":sorted(d.name for d in DOCS.values() if d.table),
              "files":{str(p.relative_to(ROOT)):sha(p) for p in files}}
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({k:v for k,v in manifest.items() if k!="files"},indent=2))

if __name__=="__main__":
    build()
