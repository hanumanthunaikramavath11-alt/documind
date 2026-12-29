# Final release checklist and GitHub publication

The release ZIP is a **complete clean source tree**, not a patch. Keep the working WSL directory and local data intact. Extract the archive to a separate directory (such as ~/DocuMind_GitHub) so there is no risk of overwriting the already-working installation. No models, private PDFs, database or virtual environment are shipped.

## Verify with your existing WSL environment

```bash
mkdir -p ~/DocuMind_GitHub
unzip -n "/mnt/c/Users/hanum/Downloads/DocuMind_v1_3_Final_Release.zip" -d ~/DocuMind_GitHub
cd ~/DocuMind_GitHub
source ~/DocuMind/.venv/bin/activate
python -m pytest -q -m "not neural"
python -m evaluation.holdout.validate
python -m evaluation.final_corpus.validate
```

The final package includes parsed and reconciled terminal summaries. Keep the actual full runner JSON safe in your original project: evaluation/final_corpus/laptop_qwen_final_v13.json. Optionally inspect it for machine paths and any identifying information before publishing a carefully redacted copy. Do not overwrite the included terminal summary with the raw runner file.

To try the clean application, copy .env.example to .env, start local Ollama, then start FastAPI and Streamlit following the main README. You can also continue running your original project directory instead of using this clean release directory.

## Publish to your own GitHub account

Create an empty repository called documind from your GitHub account, with no starter README (repository can remain private until reviewed). Review the project and dependencies' license conditions before deciding to publish.

```bash
cd ~/DocuMind_GitHub
git init -b main
git add .
git status --short
git diff --cached --stat
git ls-files '*.pdf' | wc -l
```

Expect 54 tracked synthetic PDFs. Review the names with git ls-files; confirm that only the 4, 10 and 40 synthetic datasets are present. Check that no .env, private uploads, data, weights, virtual environments, or local paths containing secrets are accidentally staged. Then:

```bash
git commit -m "Release DocuMind v1.3 with reproducible evaluation"
git remote add origin https://github.com/YOUR_USERNAME/documind.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username. Use GitHub's supported sign-in or credential flow; do not paste a password or personal access token into chat or commit one.

After publishing, GitHub Actions should run the configured CPU-only CI checks. Inspect the actual workflow result before claiming remote CI passed. Add a genuine screenshot with synthetic data to the repo, and consider pinning the project on your profile. The docs/INTERVIEW.md file contains three evidence-based resume bullets, a two-minute pitch, and 30 technical interview Q&As.

## Release boundaries

Frozen production source and scoring hashes are checked by the final benchmark. Preserve the 100-question fresh test result at 69% hybrid/70% semantic even though development accuracy was 92%. The project is a local portfolio prototype, not a production service. Hosted deployment, native Windows execution and container runtime were not verified. No GitHub remote was created by the assistant.
