"""Replay seven captured synthetic QA failures with real retrieval/NLI.

The generator is deliberately replayed, not rerun: this isolates the verifier
and citation-repair behavior from variability in the small LLM.
"""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from documind.config import Settings
from documind.service import DocuMind
from documind.types import Claim, Evidence

ROOT = Path(__file__).resolve().parents[1]
# mode, case, question, gold source/page, proposed claim, original selected quote, required answer
CASES = [
    ("semantic", "q04", "Which water resistance rating does Boreal B4 have?", "Boreal_Handbook.pdf", 2,
     "Boreal B4 has a water resistance rating of IP68.", "The water resistance rating is IP68.", "IP68"),
    ("semantic", "q12", "What is the Aurora internal storage capacity?", "Aurora_Handbook.pdf", 2,
     "The Aurora internal storage capacity is 64 GB.", "The internal storage capacity is 64 GB.", "64 GB"),
    ("semantic", "q20", "What is Boreal B4's warranty duration?", "Boreal_Handbook.pdf", 1,
     "Boreal B4's warranty duration is 1 year for hardware.",
     "It weighs 215 grams and includes a one-year hardware warranty.", "one-year"),
    ("hybrid", "q04", "Which water resistance rating does Boreal B4 have?", "Boreal_Handbook.pdf", 2,
     "Boreal B4 has an IP68 water resistance rating.", "The water resistance rating is IP68.", "IP68"),
    ("hybrid", "q07", "What is the Nimbus recovery point objective?", "Nimbus_Operations.pdf", 2,
     "The recovery point objective is 1 hour.", "The recovery time objective is 4 hours.", "1 hour"),
    ("hybrid", "q08", "How frequently does the backup process run?", "Nimbus_Operations.pdf", 2,
     "How frequently does the backup process run?", "The backup process runs every 6 hours.", "6 hours"),
    ("hybrid", "q20", "What is Boreal B4's warranty duration?", "Boreal_Handbook.pdf", 1,
     "Boreal B4's warranty duration is 1 year.",
     "It weighs 215 grams and includes a one-year hardware warranty.", "one-year"),
]


def main():
    rows = []
    with TemporaryDirectory(prefix="documind-v11-replay-") as temp:
        engine = DocuMind(Settings(profile="standard", data_dir=Path(temp), top_k=3))
        for path in sorted((ROOT / "sample_data").glob("*.pdf")):
            engine.ingest(path.name, path.read_bytes())
        for mode, case, question, doc, page, claim, quote, expected in CASES:
            def replay_generator(_question, hits):
                hit = next((h for h in hits if h.chunk.document_name == doc and h.chunk.page == page
                            and quote in h.chunk.text), None)
                return [Claim(claim, [Evidence(hit.chunk.id, quote)])] if hit else []
            engine.generator.generate = replay_generator
            answer = engine.ask(question, mode=mode)
            citations = {(c.document_name, c.page) for v in answer.claims for c in v.citations}
            good = (not answer.refused and expected.casefold() in answer.answer.casefold()
                    and citations == {(doc, page)})
            rows.append({"mode": mode, "id": case, "passed": good, "answer": asdict(answer)})
            print(f"{mode:8s} {case}: {'PASS' if good else 'FAIL'} — {answer.answer}", flush=True)
    report = {"type": "captured-generation replay; real embeddings, retrieval, reranking and NLI",
              "passed": sum(r["passed"] for r in rows), "total": len(rows), "cases": rows}
    (ROOT / "evaluation" / "results_v11_replay.json").write_text(json.dumps(report,indent=2)+"\n")
    assert report["passed"] == report["total"], report


if __name__ == "__main__":
    main()
