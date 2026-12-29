"""Exercise the real HTTP API against a running backend and synthetic PDFs."""
import os
from pathlib import Path
import httpx
from dotenv import load_dotenv


def main():
    load_dotenv()
    base = os.getenv("DOCUMIND_API_URL", "http://127.0.0.1:8000")
    folder = Path(__file__).resolve().parents[1] / "sample_data"
    with httpx.Client(base_url=base, timeout=300, trust_env=False) as client:
        print(client.get("/health").raise_for_status().json())
        files = [("files", (p.name, p.read_bytes(), "application/pdf")) for p in sorted(folder.glob("*.pdf"))]
        upload = client.post("/documents", files=files).raise_for_status().json()
        assert all(r["status"] in {"indexed", "duplicate"} for r in upload["results"]), upload
        result = client.post("/ask", json={"question": "What is the Aurora A2 battery capacity?"}).raise_for_status().json()
        print(result["answer"])
        assert not result["refused"] and "4500" in result["answer"], result
        first = result["claims"][0]["citations"][0]
        assert first["document_name"] == "Aurora_Handbook.pdf" and first["page"] == 1, first
        print("HTTP smoke test passed")


if __name__ == "__main__":
    main()
