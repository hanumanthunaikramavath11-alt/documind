# Validation record

## Frozen v1.3 release and final benchmark

- 97 deterministic/non-neural tests passed on v1.3 in the build environment; two opt-in neural tests were not re-run here. Historical v1.0 validation below is not a final-release test claim.
- Both frozen evaluation datasets passed SHA-256 and gold passage checks: 10 PDFs/50 questions (46 evidence passages), and 40 PDFs/100 questions (90 evidence passages, 16 OCR pages and 10 tables).
- Both final offline modes completed 100 cases in the build environment with 55% and 56% strict correctness. These are hash-embedding/lexical smoke baselines.
- Student laptop terminal log: both standard-profile 20-, 50- and 100-question evaluation runs completed for v1.3. On the fresh 100-question synthetic set, semantic correctness=70%, hybrid=69%, both Recall@3=100%, hybrid MRR=.9875 and mean latency=2886.50 ms. The raw on-laptop runner JSON/trace was not provided; parsed status and duration rows are archived with aggregate metrics. See [final report](../evaluation/FINAL_REPORT.md).
- Frozen app/scoring source hashes checked unchanged while creating the final distribution. The evaluation test set did not inform further production changes.
- Docker runtime, native Windows deployment, GitHub CI execution and hosted deployment are not verified. The prior WSL laptop terminal demonstrates actual inference under the student setup. No GitHub repo was published by this assistant.

## Historical initial-build validation (v1.0)

Build environment: Linux x86_64, Python 3.12.16; CPU-only (no compatible GPU found by Ollama). The environment reported about 9.7 GiB RAM. It is **not** the student's exact Windows laptop.

## Executed and passed

- Ingestion smoke check: real PDF bytes -> SQLite -> FAISS -> cited answer -> reopen persisted index.
- Installed base packages, CPU PyTorch 2.6.0+cpu, Sentence Transformers 3.4.1, Transformers 4.49.0, and all three neural models; ran actual 384-D embeddings, reranker and NLI inference.
- Final neural-inclusive `DOCUMIND_RUN_NEURAL=1 HF_HUB_OFFLINE=1 python -m pytest -q`: **30 passed**, 2 upstream deprecation warnings.
- Fresh virtual environment: pip install `-r requirements-dev.txt -c constraints-tested-linux-py312.txt`, pip check: **no broken requirements**, 29 tests passed (1 neural deselected).
- Real Tesseract OCR on a rasterized PDF; actual table extraction; cite physical pages; duplicate detection; DB reopen/deletion; quote/number checks; valid and malformed structured model response tests; mocked orchestration rejection and per-document generation test.
- FastAPI TestClient: upload multiple PDFs including invalid PDF, ask, verify, page image, Swagger/OpenAPI, delete.
- Real localhost uvicorn process, `scripts.smoke_api` pass, Streamlit HTTP health returned ok, Streamlit AppTest rendered UI and submitted chat with the expected 4500 mAh answer and highlighted source.
- Ollama 0.6.8 installed and served locally, Qwen 2.5 1.5B model pulled and inference exercised.
- Python `compileall` for project source; Docker Compose and GitHub workflow YAML parsed successfully.
- Offline and real-neural-extractive benchmarks over 20 labeled QA cases, both retrieval methods. Separate actual Qwen subset before final comparison gate patch (6/6 semantic, 5/6 hybrid) plus successful real-Qwen targeted comparison regression on final code (18 and 24 hours, both correct page citations, 26031.34 ms cold backend latency), as described in the evaluation report.

## Not exercised

- Docker image build/container runtime: Docker executable absent.
- Native Windows and WSL-specific host networking: Linux VM only.
- Full headless browser screenshot: Chromium launch failed because its executable payload was missing. Real Streamlit AppTest and server health passed; pixel-level browser inspection was not performed.
- Full 20-question Qwen benchmark with the final code: CPU latency made this expensive; see smaller paired Qwen subset (pre-gate patch), targeted comparison regression and exact reproducibility command. Earlier model-prompt prototypes were discontinued after demonstrating incomplete claims; final quote-first answer format and separate per-document generation are tested in final code.
- GitHub remote: repository prepared, not published to user account.

No performance values have been inferred from the named Intel laptop. The actual measured JSON records include failures and the profile used. Two upstream dependency warnings concern FAISS's NumPy private namespace and Starlette's TestClient adapter, not a failing test.
