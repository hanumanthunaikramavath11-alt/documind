from fastapi.testclient import TestClient
from documind.api import create_app
from conftest import pdf_bytes


def test_end_to_end_api(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["documents"] == 0
        assert client.post("/ask", json={"question": "What is the battery?"}).json()["refused"]
        files = [("files", ("one.pdf", pdf_bytes("Aurora battery capacity is 4500 mAh."), "application/pdf")),
                 ("files", ("two.pdf", pdf_bytes("Boreal battery capacity is 5200 mAh."), "application/pdf")),
                 ("files", ("bad.pdf", b"broken", "application/pdf"))]
        r = client.post("/documents", files=files)
        assert r.status_code == 201
        assert [i["status"] for i in r.json()["results"]] == ["indexed", "indexed", "error"]
        docs = client.get("/documents").json()
        assert len(docs) == 2
        answer = client.post("/ask", json={"question": "What is Aurora battery capacity?"}).json()
        assert "4500" in answer["answer"] and not answer["refused"]
        c = answer["claims"][0]["citations"][0]
        page = f"/documents/{c['document_id']}/pages/1"
        assert "4500" in client.get(page).json()["text"]
        assert client.get(page+"/image", params={"quote": c["quote"]}).headers["content-type"] == "image/png"
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.post("/verify", json={"claim": "Aurora battery capacity is 9000 mAh."}).json()["status"] == "unsupported"
        assert client.post("/ask", json={"question": "  "}).status_code == 422
        assert client.get(f"/documents/{c['document_id']}/pages/99").status_code == 404
        assert client.delete(f"/documents/{c['document_id']}").status_code == 200
        assert client.delete(f"/documents/{c['document_id']}").status_code == 404
