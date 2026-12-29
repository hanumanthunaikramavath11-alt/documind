# Installation and deployment

## Recommended hardware settings (i5-13420H, 16 GB RAM, no discrete GPU)

Use Python 3.12 (3.11 is also supported by the source, but the tested dependency snapshot is 3.12), CPU PyTorch, default 4 CPU threads, Qwen 2.5 1.5B through Ollama, and a small corpus. Model downloads and cache may require several GB of disk. No private API key is required. Do not install CUDA packages on this laptop. Use `DOCUMIND_CPU_THREADS=2` if you see excessive memory or thermal pressure. Use a persistent SSD-backed data directory. These are recommended defaults, not measurements on your exact laptop.

## WSL Ubuntu (recommended)

1. In Windows PowerShell as administrator if WSL isn't already installed:

   ```powershell
   wsl --install -d Ubuntu
   ```

   Reboot if Windows asks. In WSL, verify Python:

   ```bash
   python3 --version
   sudo apt update
   sudo apt install python3-venv python3-pip tesseract-ocr tesseract-ocr-eng libgomp1
   tesseract --list-langs
   ```

   If the distribution ships a Python outside 3.11–3.12 (for example 3.14), do not create the virtual environment using that default interpreter: Torch 2.6.0 has no compatible wheel for Python 3.14. Use a supported Python 3.12 installation or an Ubuntu 24.04 WSL distribution. Confirm `python3.12 --version` before continuing.

2. Unzip this repository to your WSL home directory, e.g. `~/projects/DocuMind` (better I/O than /mnt/c). Open via VS Code Remote – WSL: `cd ~/projects/DocuMind && code .`

3. Create the environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
   python -m pip install -r requirements.txt
   # Optionally constrain to exact tested Linux Python 3.12 dependency snapshot:
   # python -m pip install -r requirements.txt -c constraints-tested-linux-py312.txt
   python -m pip check
   cp .env.example .env
   python -m scripts.preload_models
   ```

4. Install Ollama from its official Linux distribution at https://ollama.com/download. Start it locally (if installed as a service it may already be running):

   ```bash
   ollama serve
   ```

   In a new WSL terminal:

   ```bash
   ollama pull qwen2.5:1.5b
   ollama list
   curl http://localhost:11434/api/version
   ```

5. Backend terminal (from repository root):

   ```bash
   source .venv/bin/activate
   python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000 --workers 1
   ```

6. Frontend terminal:

   ```bash
   source .venv/bin/activate
   python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
   ```

7. Open http://localhost:8501 in Windows. On supported WSL setups the loopback forwarding works automatically. If not, check WSL networking and firewalls; prefer running all services in the same environment. Backend health: http://localhost:8000/health. Swagger docs: http://localhost:8000/docs.
8. Index the four `sample_data/*.pdf` files in the UI. To test from CLI: `python -m scripts.smoke_api`.

## Native Windows 11 PowerShell alternative

- Install Python 3.12 64-bit from python.org and enable the Python launcher.
- Install Ollama for Windows from https://ollama.com/download. Run Ollama, then `ollama pull qwen2.5:1.5b`.
- Install a trusted Tesseract Windows distribution and English language data. Add its installation directory to PATH. If OCR is not finding tessdata, set `$env:TESSDATA_PREFIX="C:\Program Files\Tesseract-OCR\tessdata"` to your actual directory. For PDFs with digital text, OCR can be disabled.
- Unzip, open the project in VS Code, and use PowerShell:

```powershell
cd C:\path\to\DocuMind
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m scripts.preload_models
python -m pip check
python -m uvicorn documind.api:app --host 127.0.0.1 --port 8000 --workers 1
```

If PowerShell activation is blocked, call the virtual environment Python directly, e.g. `.\.venv\Scripts\python.exe -m uvicorn documind.api:app`. In another terminal, activate and start `python -m streamlit run frontend/app.py`. If a native FAISS wheel is unavailable for your Python/architecture, use WSL—the recommended path. Native Windows was not executable in the Linux build environment.

## Offline and neural model troubleshooting

| Symptom | Resolution |
|---|---|
| Model loading or internet error | Run `python -m scripts.preload_models`. Initial model downloads require network and storage. |
| Ollama unavailable (503) | `ollama serve` and `ollama pull qwen2.5:1.5b`; ensure URL is reachable from backend. |
| OCR warning | Install Tesseract plus selected language; check `tesseract --list-langs`. Some image-heavy/low-quality PDFs may still need external preprocessing. |
| Index signature mismatch | Select a new `DOCUMIND_DATA_DIR`; reupload documents. Do not reuse an index across different embeddings or chunking settings. |
| Port in use | Stop old process, or change uvicorn port and `DOCUMIND_API_URL` in frontend terminal. |
| Large or slow requests | Lower top_k/candidate_k, use smaller documents, keep one worker. Increase timeout only if needed. |
| No citations / refusal | Open retrieval trace; check scope, page text and candidate relevance; ask a more precise question. |
| UI cannot connect | Start FastAPI; confirm `/health`, and set `DOCUMIND_API_URL`. |
| Out of memory | Close other apps, lower threads and candidate count, use offline profile and a separate index. |

To run with no downloads using just base dependencies, use the offline instructions in README. After neural model files are downloaded, you can use `HF_HUB_OFFLINE=1` to prevent Hugging Face requests (PowerShell: `$env:HF_HUB_OFFLINE="1"`).

## Docker deployment (CPU)

Install Docker Desktop (Windows with WSL2 backend) or Docker Engine and Compose plugin in Ubuntu. This compose setup uses named volumes for application and model data, and binds UI/API to 127.0.0.1.

```bash
docker compose --profile llm up -d ollama
docker compose --profile llm exec ollama ollama pull qwen2.5:1.5b
docker compose up --build api frontend
docker compose ps
```

You can set `DOCUMIND_PROFILE=offline` before starting API/frontend; the Docker image still contains neural dependencies. Standard profile downloads HF weight files on first use. If your container cannot resolve Hugging Face, check networking. `docker compose logs -f api` shows backend errors. `docker compose --profile llm down` stops services. Named volumes survive `down`; `down -v` permanently deletes volumes and cached PDFs/model files, so use only when you intend to remove all local data.

Docker YAML was syntactically parsed; no Docker executable was available in the build environment, so the container build/runtime was not exercised here. Linux native Python is the validated deployment.

## Publish to GitHub

No remote repository was created or published automatically. Create a new **empty** GitHub repository named `documind` in your account (private or public). Review the contents and third-party licenses first. Do not commit private documents or keys.

```bash
git init -b main
git add .
git status
git diff --cached --stat
git commit -m "Build DocuMind local evidence-grounded RAG assistant"
git remote add origin https://github.com/YOUR_USERNAME/documind.git
git push -u origin main
```

The provided .gitignore excludes common secret/model/data files and permits only synthetic PDFs from `sample_data/`, `evaluation/holdout/pdfs/` and `evaluation/final_corpus/pdfs/`. Before pushing, inspect `git ls-files`; avoid saving private PDFs under any of those three directories. Confirm that all 54 synthetic PDFs are tracked and no personal uploads, model weights or .env are tracked. GitHub Actions will run CPU-friendly tests and offline evaluation. Add a screenshot from your real app with synthetic data only. The final report already includes the student's recorded measurements; preserve the full runner JSON locally, review it for identifying metadata before any public commit, and avoid overwriting the original record.

For portfolio purposes, explain exactly what is implemented, what was measured, and what remains limited instead of claiming you trained an LLM or guaranteed hallucination-free outputs.
