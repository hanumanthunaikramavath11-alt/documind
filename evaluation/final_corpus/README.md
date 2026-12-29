# DocuMind final-synthetic-1.0 evaluation

## Protocol: freeze the system before evaluation

This synthetic corpus was authored **after** DocuMind v1.3 was implemented, packaged and evaluated on the 20-question and 50-question development sets. This is a fresh reserved set, not a modification of either development dataset. The production code and previous scoring files are unchanged. SHA-256 digests of the released source and evaluator files are included in frozen_code.json. The runner refuses source drift by default and records the actual source checksums, dataset checksum, configuration and full per-question results.

The same assistant that helped implement DocuMind authored this synthetic corpus. It is neither an externally curated nor independently human-annotated real-world benchmark. It offers a stronger separation between development and fresh testing, not proof of production generalization. A human-created evaluation using independently selected real documents would be a stronger next experiment.

## Inventory

40 invented reference PDFs, 80 pages (two pages per document), ten groups of related documents in instrumentation, libraries, cloud services, wetlands, education, ferry operations, imaging experiments, inventory, arts trust reporting and facilities. Ten table documents have actual vector table grids, eight scanned documents have two raster-only pages each. Documents are intentionally concise, use uniform layouts and clean simulated scans; long-document chunking, difficult OCR, complex tables, multilingual material and external real-world document quality are not covered.

| Category | Questions |
|---|---:|
| factual | 22 |
| paraphrase | 20 |
| table | 10 |
| ocr | 8 |
| comparison | 10 |
| followup | 10 |
| unanswerable | 20 |
| total | 100 |

There are 80 answerable and 20 intentionally unanswerable questions. Answer alternatives and all 90 evidence passages are pre-annotated, with two page-bound values for each comparison. Certain negative questions contain enticing nearby quantities, and several contrast an explicitly absent value with a related value. Some tests use explicitly selected documents, especially comparisons, history and scoped negatives; other queries search all 40 documents. Multiple cases reuse passages, so questions are not statistically independent. The cases, their labels and PDF facts are original fictional material.

## Installation (no packages or application changes)

Download the archive to Windows Downloads and extract it into the existing v1.3 project. Using -n avoids overwriting any existing files.

```bash
cd ~/DocuMind
source .venv/bin/activate
unzip -n "/mnt/c/Users/hanum/Downloads/DocuMind_Final_Evaluation.zip" -d ~/DocuMind
python -m evaluation.final_corpus.validate
```

Do not upload the PDFs through Streamlit for this benchmark. The runner indexes every PDF in its own temporary directory and does not touch the user's persistent vector store. Ollama should be running with the configured Qwen model. The existing Python environment is sufficient.

## Run the frozen neural evaluation once

```bash
python -m evaluation.final_benchmark --profile standard \
    --output evaluation/final_corpus/laptop_qwen_final_v13.json
```

This runs semantic and hybrid retrieval on all 100 cases, alternates which mode runs first by question to reduce order effects, and uses the same v1.3 answer-selection pipeline in both modes. Index construction and non-scored warm-up are excluded from per-question latency. Results are checkpointed atomically during execution. A completed JSON contains 100 rows per mode, complete=true and full_dataset=true. Existing outputs will not be overwritten; specify a different filename if repeating an identical robustness experiment.

Do not use an extractive or offline run as evidence of neural Qwen quality. They are baselines:

```bash
python -m evaluation.final_benchmark --profile standard --extractive \
    --output evaluation/final_corpus/laptop_neural_extractive_final.json
```

Optional --mode hybrid executes one mode; --ids executes a subset and is not a complete final measurement. --allow-code-drift records a source mismatch and is not a clean frozen v1.3 run. Keep model weights/configuration unchanged for comparison; source hashes do not identify the model weight bytes.

## Metrics and audit

Same strict scoring functions as the 50-question development evaluation: page-level Hit@K, Recall@K, MRR@K, strict expected answer match with exact cited page set, literal quote accuracy, citation precision, unsupported-claim proxy, refusal classification accuracy, correct-refusal recall for 20 negatives, and latency. Source-bound comparison checks require the corresponding fact on the corresponding page. Gold answers and pages do not enter RAG prompts or retrieval; only the user question, explicit selected files, and conversation context enter the system.

Expected string matching can penalize valid equivalent language, and page/quote accuracy alone does not prove semantic support. Review wrong answers and a sample of passing answers against the original PDFs. The unsupported-claim rate is a proxy, not a complete semantic hallucination measurement. review_template.csv provides fields for an optional independent reviewer; never adjust gold labels to reward an output simply because the model produced it. If there is a verified annotation error, disclose the change, retain original results and version the corpus instead of silently changing it.

## Measured build validation

- All 40 PDF files and the dataset passed SHA-256 checks. All 80 pages render; all 16 scanned pages are image-only and OCR successfully. All 10 tables were extracted, and all 90 gold quotes were located on their labeled pages. All answer alternatives have a matching reference (at least one alternative per required group). Visual inspection of all rendered pages found no clipping.
- The full offline hash-embedding/lexical extractive baseline completed on the frozen code, with 100 cases per mode and 80 chunks.

| Offline metric | Semantic | Hybrid |
|---|---:|---:|
| Overall strict correctness | 55% | 56% |
| Answerable correctness | 62.5% | 63.75% |
| Recall@3 | 94.37% | 97.5% |
| MRR@3 | .8750 | .9688 |
| Citation precision | 72.53% | 74.73% |
| Negative refusal recall | 25% | 25% |
| Mean latency | 2.07 ms | 2.69 ms |

These smoke-test measurements intentionally exercise the older lightweight extractive branch, not the Qwen standard profile. Do not tune production code on this new benchmark based on these results. The student subsequently ran the full standard-profile evaluation. See [FINAL_REPORT.md](../FINAL_REPORT.md) and [the parsed terminal summary](laptop_v13_terminal_summary.json). The full runner JSON with answer traces was not supplied to the build environment.

## Archive files

- pdfs/: 40 ready-to-use PDFs. dataset.json: 100 questions and annotations.
- manifest.json: frozen PDF and dataset checksums and counts.
- frozen_code.json: checksums of v1.3 production modules and reused scoring modules.
- validate.py: validation command; source.py and build.py: optional reproduction source. The generator requires ReportLab while normal runtime does not; build in a new empty copy, then expect a new manifest if package versions differ.
- results_offline_smoke.json and validation.log: actual execution evidence.
- DEVELOPMENT_RESULTS.md: previous development scores from the student's pasted terminal log, not a claim about the new corpus.
- review_template.csv: optional human review record.

After the first standard run, preserve the JSON and report it as a fresh synthetic test. If code is changed using these answers or failures, this set becomes development data and a new final evaluation is needed.
