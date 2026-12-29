# Technical design and course connections

## How the system works

1. **Extraction:** PyMuPDF reads each PDF page; metadata gives title/author. OCR is attempted for pages with sparse text via Tesseract, and table rows are serialized when detected. Normalization uses Unicode NFKC, whitespace cleanup and dehyphenation. The page stays the citation unit. Physical page numbers start at one.
2. **Chunking:** Sliding 160-word windows with 32-word overlap preserve local context. For N words, step = size - overlap; windows never cross a page. Word windows are easy to inspect, although transformer token counts are not identical. A production system might use tokenizer-aware sentence boundaries.
3. **Embeddings:** all-MiniLM-L6-v2 maps chunks and questions into 384-dimensional semantic vectors. A bi-encoder computes document vectors independently, so they are reusable for queries. Normalization creates unit vectors.
4. **Storage:** SQLite stores original bytes, metadata, normalized pages, chunks and float32 embeddings in atomic transactions. FAISS IndexFlatIP is reconstructed from persisted vectors, avoiding mismatched indices and unsafe serialization. SHA-256 deduplicates identical PDFs. A signature rejects incompatible embedding/chunk configurations.
5. **Candidates:** FAISS ranks by cosine similarity (normalized inner product); BM25 supplies exact terms (model numbers, acronyms). Reciprocal rank fusion combines rankings without assuming raw scores share a scale.
6. **Reranking:** A compact cross-encoder jointly reads the query and each candidate passage. Hybrid retrieval reranks fused candidate chunks; both standard answering modes then rank complete evidence units within the returned chunks. Sigmoid scores guide selection, not calibrated probabilities.
7. **Question and comparison handling:** The user can scope document IDs. For follow-ups, a simple pronoun/continuation heuristic appends the previous user question. Comparison reserves slots across 2–8 documents, then requires evidence from every selected document. No answer is synthesized from a previous assistant's unverified claims.
8. **Grounded generation:** Complete, page-local evidence units preserve literal quote offsets and table headers. Question constraints reject mismatched entities, fiscal periods, units, clear relation types and missing fields. Unambiguous table ID + column lookups return the original row directly. Other candidates receive shared cross-encoder ranking with subject hints and page diversity. A local Qwen reader proposes a validated source ID and exact answer substring, not an original factual sentence.
9. **Verification:** For ambiguous evidence, independently read the proposed source quote and check agreement of literal answer spans. A bounded alternative is allowed only if it has its own valid extraction; single relation-bound, compatible passages can use one reader call. Unknown IDs, missing/mismatched spans, incompatible entities/units and unsupported comparisons fail closed. The independent claim-check API retains NLI and numeric guards. This is not a truth oracle: the small reader and checker can make correlated answerability errors, and lexical constraints can fail on paraphrases.
10. **UI:** Streamlit accesses the API over HTTP. Each accepted source displays the document, page, exact passage with marked quote, and optional page image. Retrieval trace and rejected claims explain behavior. The frontend presents a local document workspace, not a substitute for PDF review.

## Mathematics

### Cosine similarity

For query vector q and passage vector d:

```text
cos(q,d) = (q · d) / (||q||₂ ||d||₂)
         = Σ qᵢ dᵢ  for unit-normalized vectors
```

The index uses maximum inner product search. Dense search complexity is O(Nd) with N chunks and d dimensions; storage for 12,000 vectors × 384 × 4 bytes is about 18.4 MB (before database/model/PDF overhead). Exact search is acceptable for laptop-scale corpora.

### BM25

For term t, document/chunk d, frequency f(t,d), document length |d| and corpus mean length avgdl:

```text
BM25(q,d) = Σ IDF(t) · [f(t,d)(k₁+1)] /
                       [f(t,d)+k₁(1-b+b|d|/avgdl)]
IDF(t) = ln(1 + (N-df(t)+0.5)/(df(t)+0.5))
```

k₁ controls frequency saturation; b adjusts length normalization (rank_bm25 defaults k₁=1.5, b=0.75). The positive IDF is used to avoid negative scores on tiny corpora.

### Reciprocal rank fusion

```text
RRF(d) = Σ 1/(60 + rankᵢ(d))
```

Rank starts at one. Candidates absent from a retriever contribute zero for that list. Semantic and lexical ranks are fused before reranking; the raw similarity and BM25 scores remain available for diagnostics.

### Transformer attention, bi- versus cross-encoders

```text
Attention(Q,K,V) = softmax(QKᵀ / sqrt(d_k)) V
```

Self-attention lets each token attend to context. A bi-encoder represents each sequence separately for scalable retrieval. A cross-encoder jointly attends over a query–passage pair, improving discriminative relevance at higher inference cost. A cross-encoder typically cannot reuse a standalone passage embedding as its final score.

### Entailment

A classifier maps premise and hypothesis to contradiction, entailment or neutral. Softmax transforms model logits into normalized class values, but threshold 0.85 is not proof or calibrated factual confidence. Numeric consistency and exact-source checking independently guard some failure modes.

### Benchmark metrics

For gold page set G and returned distinct page list R@K:
- Hit@K = indicator that R intersects G (mean over answerable items).
- Recall@K = |R ∩ G| / |G|.
- Reciprocal rank = 1 / rank of first gold page (zero if absent).
- Answer correctness = required strings and exact gold citation page coverage; expected refusals pass when refused.
- Citation precision = citations on labeled gold pages / all delivered citations. Literal quote accuracy checks source text independently.
- Unsupported-claim-rate proxy = delivered claims with non-gold or nonliteral citations divided by all delivered claims. This is **not** a true semantic hallucination rate; human/NLI review and richer labels are needed.
- Refusal accuracy = refused status matches label; negative refusal recall = fraction of deliberately unanswerable questions refused.
- Latency reports backend mean, median, p95, measured on the actual build VM.

## How this connects to IIT Kharagpur coursework

| Course | Interview connection |
|---|---|
| Machine Learning | Vector similarity, ranking features, threshold selection, recall/MRR, validation vs test sets |
| Introduction to Deep Learning | Neural representations, inference, softmax, CPU efficiency, quantization |
| Introduction to NLP | Tokenization, stemming, normalization, BM25, literal evidence alignment |
| Advanced NLP: Sequence Models | Transformer attention, encoder/cross-encoder, coreference limits, entailment modeling |
| Foundations of Computer Vision | Rasterizing PDF pages, OCR, bounding regions and table/layout limitations |
| Generative AI | Decoder LLM generation, context constraints, structured outputs, grounded prompting |
| Building LLM Applications | RAG orchestration, persistent vector store, API integration, observability, evaluation and deployment |

## Alternatives and design choices

| Current decision | Alternative | Why not first version? |
|---|---|---|
| PyMuPDF + Tesseract | layout-aware OCR / vision-language models | More computationally expensive; scanned/table-heavy documents need future work |
| MiniLM 384-D | BGE/E5 larger encoders | More RAM/compute; compact baseline is practical |
| FAISS flat IP + SQLite | HNSW/IVF, Qdrant, pgvector | Exact search and transactional metadata suffice at this scale |
| BM25 + RRF | Learned fusion or sparse neural retrieval | Needs larger labeled data and more calibration |
| MiniLM cross-encoder | Larger rerankers | CPU latency tradeoff |
| Qwen 1.5B Ollama | Qwen 3B/7B or Llama | Bigger may improve generation but increase memory and time |
| Direct code | RAG frameworks | Explicit algorithms and testability are valuable for interview explanation |
| NLI + exact quote | External judge or human evaluation | Local, reproducible guard; not equivalent to human truth adjudication |

## Known limitations and future improvements

The source can be inaccurate; evidence support is not real-world truth. The LLM can be misled; prompt injection defense is not complete. Exact quotes can be relevant but insufficient to answer the actual question, and NLI can make errors. Calibrating abstention requires an independent larger labeled corpus (not the small synthetic benchmark). Multi-hop cross-document reasoning and contradictions require explicit reasoning plans; comparison here retrieves distinctly and enforces coverage, without robust arithmetic/temporal inference. OCR only activates on sparse pages and may miss text in mixed pages. Tables are plain serialized rows, not guaranteed structure. Printed page labels, encrypted PDFs, other file types and full-text highlighting of OCR normalized text are not supported. Follow-up handling does not carry a long conversation memory or do entity resolution. Ingestion and queries serialize within one process; no production authentication, queue, RBAC, encryption or observability stack. Add user isolation, authenticated access, indexing jobs, caching, token-aware segmentation, incremental FAISS, approximate search and human-labeled claim-level evaluations as scale increases.

The offline profile is intentionally conservative and lexical. It may return a source quote that is topical but does not answer a question, or refuse an answerable paraphrase; do not present it as a neural model.


## Experimental takeaway from the frozen fresh test

A 40-PDF/100-question synthetic test, authored after the v1.3 code freeze, obtained 100% Recall@3 in both modes, but only 70% semantic and 69% hybrid strict correctness. Hybrid MRR@3 improved from .9437 to .9875. Because retrieval found the labeled pages, the next development focus is the common evidence selection, query interpretation, and abstention policy. Nine of the 20 hybrid unanswerable cases failed and the paraphrase/follow-up categories were 45% and 50%. Gold-page validation does not prove semantic truth. See [the complete evaluation report](../evaluation/FINAL_REPORT.md), including provenance and limitations.
