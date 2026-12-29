# DocuMind — Intelligent AI Document Assistant

**Local-first, evidence-grounded multi-document RAG (v1.3).** Upload PDFs, ask natural-language questions, inspect page citations and highlighted evidence, compare documents, and verify factual claims. Designed for a CPU-only laptop and an AI/ML/SDE internship portfolio.

![DocuMind architecture](docs/architecture.png)

## Results at a glance

The frozen v1.3 system was run on the student's Intel i5-13420H/16 GB RAM CPU laptop using a fresh 100-question synthetic corpus of 40 PDFs.

| Metric (fresh test, K=3) | Semantic RAG + Qwen | Hybrid RAG + Qwen |
|---|---:|---:|
| Recall@3 | 100% | 100% |
| MRR@3 | .9437 | .9875 |
| Strict answer correctness | 70% | 69% |
| Citation precision | 82.93% | 81.93% |
| Negative refusal recall | 60% | 55% |
| Mean response latency | 2.57 s | 2.89 s |

On the 50-question **development** set, hybrid strict correctness rose from 60% (v1.1) to 92% (v1.3); the fresh test was only 69%, revealing a generalization gap. Hybrid retrieved the first relevant page at a better rank but did not improve downstream correctness. The source is frozen; this result is preserved rather than tuning to the test.

[Full report, methodology and limitations](evaluation/FINAL_REPORT.md) · [Fresh evaluation corpus](evaluation/final_corpus/README.md) · [Parsed laptop terminal measurements](evaluation/final_corpus/laptop_v13_terminal_summary.json)

The fresh corpus is synthetic and authored by the same assistant that helped with implementation; this is not independent human annotation or evidence of real-world accuracy. Citation support and hallucination are evaluated using a gold-page/literal-quote proxy, not a semantic truth guarantee.

<!-- documind-demo:start -->
## Application demo

Actual local DocuMind screenshots using the two fictional sample handbooks, standard profile (local Qwen and neural retrieval). These are illustrative examples, not aggregate benchmark results.

### PDF upload and indexing

Two original sample handbooks uploaded through the real DocuMind API and displayed in the document library.

![PDF upload and indexing](docs/screenshots/01-upload.png)

### Evidence-grounded question answering

Battery capacity with the highlighted source quotation and a physical page citation.

![Evidence-grounded question answering](docs/screenshots/02-citations.png)

### Multi-document comparison

Compare operating time per charge, with evidence from both handbooks.

![Multi-document comparison](docs/screenshots/03-comparison.png)

### Claim verification

Check a factual claim against the selected source documents.

![Claim verification](docs/screenshots/04-verification.png)

### Insufficient-evidence refusal

Refuse a question that cannot be answered from the selected documents.

![Insufficient-evidence refusal](docs/screenshots/05-refusal.png)

<!-- documind-demo:end -->

## Features

- Multiple PDF uploads, physical page numbers, metadata, OCR for sparse/scanned pages, best-effort table extraction, configurable overlapping word windows.
- Sentence Transformers, 384-D normalized embeddings, exact cosine FAISS search, SQLite persistence, BM25, reciprocal rank fusion, cross-encoder reranking.
- Qwen locally via Ollama; question-conditioned evidence constraints, exact table row/column lookup, literal answer-span selection, independent reading of ambiguous evidence and a separate NLI claim checker.
- Explicit document scope and balanced comparison retrieval; conservative follow-up handling.
- FastAPI with OpenAPI/Swagger; Streamlit document workspace, chat, claim checker, highlighted sources, physical PDF page previews and retrieval trace.
- 54 original synthetic PDFs across three separate evaluation splits (20, 50 and 100 questions), reproducible benchmarks, 97 passing non-neural tests, Docker configuration and CI workflow.

## Quick start (recommended: WSL Ubuntu, Python 3.12)

Use Python 3.12 specifically; Python 3.14 cannot install the pinned CPU Torch 2.6.0 wheel. If 3.12 is missing, use the [installation guide](docs/INSTALLATION.md). You need Python 3.12, Tesseract and Ollama. No GPU, paid API or API key is needed. First downloads require internet and a few GB of disk space. Run all commands from the extracted `DocuMind/` directory.

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip tesseract-ocr tesseract-ocr-eng libgomp1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
cp .env.example .env
python -m scripts.preload_models
```

Install Ollama using its official Linux or Windows distribution (https://ollama.com/download). For WSL, we recommend Ollama and both Python processes in the same WSL environment. In a terminal start Ollama, unless already running:

```bash
ollama serve
```

In another terminal:

```bash
ollama pull qwen2.5:1.5b
ollama list
```

Start the backend (terminal 1), then the UI (terminal 2). Activate the same virtual environment in each terminal.

```bash
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://localhost:8501**; API docs: **http://localhost:8000/docs**. Upload the synthetic PDFs in `sample_data/` and click **Index documents**. Try:

- What is the Aurora A2 battery capacity?
- What is its return period? (follow-up after an Aurora question)
- Select Aurora and Boreal, turn on comparison mode, then ask: Compare operating time per charge.
- Verify claim: The Aurora A2 battery capacity is 4500 mAh.
- Ask a question outside the documents; the system should refuse when evidence is insufficient.

A first neural query may be slow because models load lazily. API server online does not guarantee Ollama or model downloads are ready.

### Offline demonstration (no model weights or Ollama)

This explicitly separate mode runs from the lighter base requirements. It is **not neural semantic RAG**: it uses deterministic feature hashing, BM25, lexical reranking and exact source quotations. It demonstrates the complete UI, file indexing, retrieval and persistence. Its answers are less reliable for semantic questions.

```bash
python -m pip install -r requirements-base.txt
export DOCUMIND_PROFILE=offline
export DOCUMIND_DATA_DIR=data/offline
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000 --workers 1
# In another activated terminal:
python -m streamlit run frontend/app.py
```

On Windows PowerShell use `$env:DOCUMIND_PROFILE="offline"` and `$env:DOCUMIND_DATA_DIR="data/offline"`. See [installation guide](docs/INSTALLATION.md) for complete Windows/WSL and Docker instructions.

## Architecture and code map

| File | Responsibility |
|---|---|
| `documind/config.py` | Typed configuration, environment variables, bounds |
| `documind/pdf.py` | Text extraction, OCR, tables, page-local chunking, page preview |
| `documind/models.py` | Lazy CPU model adapters: embeddings, reranker, NLI, Ollama |
| `documind/store.py` | Transactional SQLite persistence; rebuild FAISS from persisted vectors |
| `documind/retrieval.py` | Normalized-vector search, BM25, RRF, cross-encoder, document balancing |
| `documind/verification.py` | Exact source lookup, numeric verification, NLI, citation offsets |
| `documind/answering.py` | Qwen literal span reader/checker, exact table lookups, generation trace |
| `documind/question_policy.py` | Question constraints, entity and relation compatibility |
| `documind/service.py` | Ingest, question context, retrieve, generate, verify, refuse |
| `documind/api.py` | Typed HTTP API; docs via Swagger, status/errors and PDF page preview |
| `frontend/app.py` | Streamlit UI; evidence, scope, retrieval trace, verification |
| `evaluation/` | Manual gold labels, benchmark, measured JSON results |
| `tests/` | Unit, integration, OCR/table and opt-in neural tests |
| `scripts/` | Synthetic data, model preload, real HTTP smoke test |
| `docs/` | Architecture, install, API, technical design, interview prep |

See [model versions and weights](docs/MODELS.md) and [full project tree](docs/PROJECT_TREE.txt).

The architecture deliberately avoids LangChain and paid infrastructure: direct adapters and explicit dataflow make algorithms, failure cases, testing and interviews easier to understand.

## Configuration and privacy

Copy `.env.example` to `.env`. Every backend setting uses the `DOCUMIND_` prefix. Important values: `PROFILE`, `DATA_DIR`, `EMBEDDING_MODEL`, `RERANKER_MODEL`, `NLI_MODEL`, `OLLAMA_URL`, `OLLAMA_MODEL`, `CPU_THREADS`, `CHUNK_WORDS`, `OVERLAP_WORDS`, `TOP_K`, `CANDIDATE_K`, and verification thresholds. Environment variables override the dotenv file.

Keep standard and offline indexes separate. Changing embedding model or chunking requires a fresh index. Identical PDFs are deduplicated by SHA-256; original name from the first upload is retained. Page numbers count physical PDF pages, beginning at 1, not printed labels.

PDFs, clean text, metadata and embeddings are stored in local SQLite; no document text is sent to Hugging Face (model weights are downloaded; inference is local). Ollama receives selected passages at the **configured URL**; do not set it to an untrusted remote host. The default server is single-user, local-only, no authentication or tenant isolation. Bind to loopback, never expose untrusted PDFs or the API publicly. Local files are not encrypted by the app. Deletion is logical; SQLite backups/WAL/free pages may retain bytes. Do not commit private documents, .env, data, weights or database files.

## Tests and benchmark

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
# Real neural tests (weights must be present)
DOCUMIND_RUN_NEURAL=1 python -m pytest -q
# Real localhost smoke test after starting API; inserts synthetic docs
python -m scripts.smoke_api
python -m scripts.smoke_streamlit
# Recreate fixtures
python -m scripts.make_samples
# Compare retrieval approaches reproducibly
python -m evaluation.benchmark --profile offline --output evaluation/results_offline.json
python -m evaluation.benchmark --profile standard --extractive --output evaluation/results_neural_extractive.json
python -m evaluation.benchmark --profile standard --output evaluation/results_qwen_rerun.json
```

The third benchmark requires Ollama running with Qwen. Add `--ids q01 q05 q13 q15 q16 q18` to reproduce the smaller generative subset benchmark. Per-case records report retrieved pages, expected answer strings, actual answer, citations, refusals, latency and failures. See [evaluation report](evaluation/REPORT.md) for actual measured results and caveats. The benchmark uses a fixed top-3 and compares semantic-only against hybrid chunk retrieval with the **same** sentence-level evidence selection and verification policy. See [v1.3 update](docs/V1_3_UPDATE.md) for measured development results, limitations and the answerability policy. It is not a claim of production-level accuracy.

### Fresh evaluation (40 PDFs, 100 cases)

Use the frozen v1.3 pipeline; do not tune on the final corpus. The benchmark indexes its own temporary store and preserves each completed output.

```bash
python -m evaluation.holdout.validate
python -m evaluation.final_corpus.validate
python -m evaluation.final_benchmark --profile standard \
    --output evaluation/final_corpus/laptop_qwen_final_v13_repeat.json
```

See [the current final report](evaluation/FINAL_REPORT.md). The standard benchmark above requires local HF model weights and Ollama. The included offline results only exercise the hash/lexical baseline. See [validation history](docs/VALIDATION.md) for what was and was not tested.

## API examples

```bash
curl --fail -F "files=@sample_data/Aurora_Handbook.pdf" -F "files=@sample_data/Boreal_Handbook.pdf" http://localhost:8000/documents
curl --fail http://localhost:8000/documents
curl --fail -H 'Content-Type: application/json' -d '{"question":"What is the Aurora A2 battery capacity?","mode":"hybrid"}' http://localhost:8000/ask
curl --fail -H 'Content-Type: application/json' -d '{"claim":"The Aurora A2 battery capacity is 4500 mAh."}' http://localhost:8000/verify
```

See [API reference](docs/API.md) for all endpoints, field semantics and errors.

## Docker

```bash
docker compose --profile llm up -d ollama
docker compose --profile llm exec ollama ollama pull qwen2.5:1.5b
docker compose up --build api frontend
```

For offline: `DOCUMIND_PROFILE=offline docker compose up --build api frontend`. Named volumes hold document data and downloaded weights. Docker configuration is supplied; consult the validation report for tests actually performed.

## Tradeoffs and next steps

DocuMind is bounded to a modest single-user corpus and exact FAISS (linear scan), not an enterprise-scale vector system. OCR and table extraction are best-effort. Verification is conservative but not a mathematical truth oracle: a cited source may itself be wrong, the reranker and NLI can err, and a grounded quote can be irrelevant to a question. Follow-ups use simple recent-question heuristics; complex coreference or multi-hop synthesis may fail. Strict numerics/quotes can reject equivalent/paraphrased facts. Small LLMs may refuse or generate invalid structured output; a larger model can trade RAM and latency for quality.

Future work: better query rewriting, calibrated abstention on larger independent datasets, token-aware/sentence-aware chunks, multi-hop retrieval, document ownership/authentication, asynchronous indexing jobs, metadata filters, HNSW/IVF for scale, PDF layout models and dedicated human claim grading.

**Portfolio:** [technical explanation](docs/TECHNICAL.md) · [30 technical interview questions, two-minute pitch, resume bullets](docs/INTERVIEW.md) · [GitHub publishing and release checklist](docs/PUBLISH_CHECKLIST.md).

## License

MIT for DocuMind's source code and synthetic data. External libraries and models retain their respective licenses (in particular, PyMuPDF is distributed under AGPL/commercial terms; review compatibility before redistribution or deployment); model weights are not included. Review their licenses before redistribution. No confidential documents or paid APIs are required.
