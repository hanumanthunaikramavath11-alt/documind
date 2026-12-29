# FastAPI reference

Base URL: `http://127.0.0.1:8000`. Swagger: `/docs`, schema: `/openapi.json`.

| Method | Path | Purpose |
|---|---|---|
| GET | /health | API online, profile, model names, document/chunk counts |
| GET | /documents | List indexed document metadata |
| POST | /documents | Multipart repeated `files` fields, up to configured file/size limits |
| DELETE | /documents/{document_id} | Delete document/pages/chunks and refresh indexes |
| GET | /documents/{document_id}/pages/{page} | Normalized page text, extraction method, table count, warnings |
| GET | /documents/{document_id}/pages/{page}/image?quote=... | PNG physical page preview and best-effort literal highlights |
| POST | /ask | Scoped RAG question, comparison and user-question history |
| POST | /verify | Check a factual claim against retrieved evidence |

## Upload

```bash
curl -F "files=@sample_data/Aurora_Handbook.pdf" http://localhost:8000/documents
```

HTTP 201 returns a per-file `results` array with `status`: `indexed`, `duplicate`, or `error`. Partial batch failures do not roll back successful PDFs. Document IDs are SHA-256 content hashes. Files larger than the configured size and encrypted/bad/no-text PDFs are rejected. The API reads each bounded upload; Starlette may spool multipart data before handlers run. Do not expose this local service to untrusted clients. For public deployment add reverse-proxy request limits plus auth and quotas.

## Question

```json
{
  "question": "Compare battery capacity",
  "document_ids": ["first-document-id", "second-document-id"],
  "history": [],
  "compare": true,
  "mode": "hybrid"
}
```

- `document_ids` omitted/null = all documents; [] = no documents; unknown IDs give 422.
- `compare`: 2–8 scoped documents; each gets reserved retrieval slots. If no accepted evidence from every document, answer refuses.
- `history`: up to five recent user questions; the final one may be used for local follow-up context.
- `mode`: `hybrid` (FAISS + BM25 fusion + reranking) or `semantic` (FAISS only). Both use the same generator and evidence verifier.

Response fields:

| Field | Meaning |
|---|---|
| question / resolved_question | Original and contextualized question |
| answer | Accepted factual claims with document and physical page labels, or refusal |
| refused | Whether no complete supported answer was delivered |
| claims | Accepted text, support reason, entailment score (if available), citations |
| rejected_claims | Unsupported generated claims withheld from the answer |
| retrieved | Ranked hits with chunk metadata and scores (trace, not evidence approval) |
| latency_ms | Backend elapsed time including retrieval and model inference |
| mode / profile | Actual retrieval method and runtime profile |

Each citation has `chunk_id`, `document_id`, `document_name`, `page`, `quote`, `passage`, `start`, and `end`. The start/end offsets index the citation passage, not the original PDF glyph layout. Chunk offsets in retrieval traces index normalized page text. If table/OCR text cannot be matched directly to PDF glyphs, the highlighted normalized quote remains available.

## Verify

```json
{"claim":"The Aurora A2 battery capacity is 4500 mAh."}
```

Returns `supported` or `unsupported`. The latter includes missing evidence, contradictions, numeric mismatch or NLI unavailability; it **does not establish falsity**. In offline mode claims require direct quotation.

## Errors and concurrency

HTTP 422 for validation/invalid scope, 404 for missing page/document, 503 when a required model is unavailable, and 201 with per-file errors for failed upload items. Unexpected errors are handled by FastAPI with standard 500 responses and server logs; logs omit document bodies. Model loading/inference is synchronous and guarded with a service mutex, so use one API worker per index directory; this is intentional laptop-first serialization, not a distributed index.
