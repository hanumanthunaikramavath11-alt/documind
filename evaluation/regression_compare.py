"""Targeted real-model regression for the comparison evidence gate."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from documind.config import Settings
from documind.service import DocuMind

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory(prefix="documind-comparison-") as temp:
        engine = DocuMind(Settings(profile="standard", data_dir=Path(temp), top_k=3))
        docs = {}
        for path in sorted((ROOT / "sample_data").glob("*.pdf")):
            d, _ = engine.ingest(path.name, path.read_bytes())
            docs[path.name] = d.id
        ans = engine.ask("Compare operating time per charge.", compare=True, mode="hybrid",
                         document_ids=[docs["Aurora_Handbook.pdf"], docs["Boreal_Handbook.pdf"]])
        good = (not ans.refused and "18 hours" in ans.answer and "24 hours" in ans.answer
                and {(c.document_name,c.page) for claim in ans.claims for c in claim.citations}
                == {("Aurora_Handbook.pdf",1), ("Boreal_Handbook.pdf",1)})
        result = {"case": "q13", "passed": good, "note": "Cold targeted regression after comparison gate change; not a paired benchmark.",
                  "answer": asdict(ans)}
        (ROOT/"evaluation/results_comparison_regression.json").write_text(json.dumps(result,indent=2)+"\n")
        print(ans.answer, ans.latency_ms, "ms", flush=True)
        assert good, result


if __name__ == "__main__":
    main()
