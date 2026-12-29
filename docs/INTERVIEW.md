# Interview preparation — IIT Kharagpur AI/ML/SDE portfolio

## Resume bullets (adapt only after reproducing and understanding the work)

- Developed a CPU-first multi-document RAG assistant with FastAPI, Streamlit, PyMuPDF/Tesseract, 384-dimensional Sentence Transformer embeddings, FAISS and SQLite persistence, supporting OCR, table extraction and page-level evidence citations.
- Implemented dense + BM25 retrieval, reciprocal rank fusion and cross-encoder reranking with a Qwen-based literal evidence reader, answerability checks and an independent NLI claim-verification endpoint; achieved 100% Recall@3 and 0.9875 MRR@3 on a fresh 100-question synthetic test across 40 PDFs.
- Built reproducible synthetic evaluation suites and 97 passing deterministic tests; improved hybrid strict correctness from 60% to 92% on a 50-question development set and measured 69% on the frozen 100-question fresh test with 2.89 s mean CPU latency.

Describe the tests as deterministic/non-neural; two opt-in neural tests were not re-run in the final packaging environment. The earlier project history includes real neural and localhost integration runs, but do not present those as final-release reruns. Clearly distinguish fresh synthetic and development scores. Do not claim enterprise deployment, model training, a true semantic hallucination rate, or solo work you cannot explain. The project was built with AI engineering assistance, and the student ran the laptop benchmarks.

## Two-minute interview explanation

“DocuMind is a local Retrieval-Augmented Generation assistant for PDFs. The design goal is to answer questions using inspectable document evidence without needing a GPU or paid API.

During ingestion, PyMuPDF extracts page text and tables, Tesseract handles image-only pages, and the system cleans and divides the text into overlapping chunks without crossing page boundaries. Metadata and embeddings are persisted in SQLite, and FAISS reconstructs a cosine-search index using normalized 384-dimensional MiniLM embeddings.

When a question arrives, the backend combines dense FAISS retrieval with BM25 keyword retrieval through reciprocal rank fusion. A lightweight cross-encoder reranks the candidate chunks. The service then constructs complete source sentences and table rows. Local Qwen 2.5 through Ollama is asked to select an evidence identifier and literal answer span; the server validates them and, for ambiguous evidence, asks the model to read that passage again. Exact scoped table cells can be returned deterministically. The separate claim-verification endpoint additionally uses NLI and numeric checks. Answers are cited with the actual physical PDF page, not a page number invented by the model.

I evaluated semantic and hybrid retrieval under the same answer selection pipeline. The development benchmark improved from 60% to 92% hybrid correctness. But after freezing v1.3, 100 fresh synthetic questions across 40 PDFs showed 69% hybrid correctness and 70% semantic correctness. Recall@3 was 100% in both, while hybrid MRR increased from 0.9437 to 0.9875. This demonstrated that finding the correct page isn't the same as answering correctly. The hybrid system averaged 2.89 seconds on my CPU laptop. The next improvements should be better query understanding and answerability calibration, validated on independently selected documents. I packaged the system as a typed FastAPI backend and Streamlit interface with Docker configuration and a reproducible evaluation harness.”

## 30 technical interview questions and answers

### NLP, ML and RAG

**1. What problem does RAG solve?**  
LLMs have fixed learned knowledge and can invent facts. RAG retrieves relevant external passages at inference time and conditions generation on those passages. It makes knowledge updates possible without retraining and provides inspectable evidence, but retrieval and generation can still fail.

**2. Why not fine-tune Qwen on the PDFs?**  
Fine-tuning is costly, may not memorize exact facts reliably, and must be repeated when documents change. RAG indexes new PDFs immediately, preserves document/page provenance, and is practical on a CPU laptop. Fine-tuning could improve task behavior independently.

**3. How are documents represented as vectors?**  
A Sentence Transformer encodes each text chunk into a fixed-dimensional vector (384 for all-MiniLM-L6-v2). We L2-normalize these vectors and store float32 values. The question uses the same model and normalization.

**4. What is cosine similarity and why normalize?**  
Cosine is the dot product divided by both L2 norms. Normalization makes inner product equal to cosine, so FAISS's inner-product index gives the desired ranking without computing norms for every query.

**5. Why FAISS IndexFlatIP, rather than HNSW or IVF?**  
FlatIP does exhaustive exact comparisons and requires no training. At a small bounded corpus, simplicity and recall are worth O(Nd) cost. HNSW or IVF becomes useful when N grows large enough that exact scans are expensive.

**6. Why chunk documents?**  
Page text or whole documents can be too long and dilute relevance. Chunking limits context, preserves useful local passages and makes embeddings/retrieval finer-grained. Overlap reduces boundary loss at the cost of duplication.

**7. How do you choose chunk size and overlap?**  
I used 160 words and 32 overlap (configurable) as an understandable CPU-friendly starting point, not an experimentally optimal result. I would sweep sizes against held-out recall, citation correctness and context budget; token-aware boundary selection is a future improvement.

**8. Explain BM25.**  
BM25 sums query term contributions using IDF, saturated term frequency and document-length normalization. It works well for exact words, model numbers and acronyms. It cannot easily match different wording with similar meaning.

**9. Why hybrid search?**  
Dense and sparse retrieval capture complementary signals. Dense embeddings handle semantic similarity; BM25 retains rare exact terms. Fusion increases candidate diversity and can improve ranking, but does not guarantee higher scores for every corpus.

**10. What is reciprocal rank fusion?**  
For each candidate, sum 1/(60 + rank) over the retrievers where it appears. It avoids mixing differently scaled raw cosine and BM25 scores. The fused shortlist is then reranked.

**11. Bi-encoder versus cross-encoder?**  
The bi-encoder computes separate reusable question and passage vectors; retrieval is efficient. The cross-encoder processes a query and passage jointly, allowing token interactions and better relevance scoring. It is too costly to apply to every passage, so it reranks only a shortlist.

**12. How does transformer self-attention work?**  
Queries, keys and values are learned projections of token representations. Attention scores are scaled query-key dot products, normalized by softmax, and used to weight values. This lets token representations incorporate context.

**13. What is reranking versus retrieval?**  
Retrieval quickly gathers likely candidates; reranking spends more compute to order that small set. A reranker cannot recover documents that candidate retrieval entirely missed.

**14. How do you handle follow-up questions?**  
The current implementation detects pronouns or continuation phrases and includes the latest user question as additional context. It avoids using prior assistant claims as evidence. This is a simple heuristic rather than full conversational query rewriting.

**15. How does comparison across documents work?**  
The API scopes selected document IDs and retrieves per-document candidates, allocating result slots round-robin. Neural mode requests per-document claims and the server verifies each. It refuses if any selected document lacks accepted evidence, mitigating one source dominating the answer.

### Generation, verification and evaluation

**16. Why Ollama and Qwen 1.5B?**  
Ollama provides a simple local HTTP inference API for quantized models; Qwen 1.5B is compact enough for CPU experimentation. Quality is lower than larger models and CPU latency is nontrivial. Hardware and actual benchmark results determine whether a larger model is practical.

**17. What is prompt engineering in this project?**  
The system prompt explicitly restricts the model to supplied evidence, treats passage text as untrusted data, requires structured JSON with an allowed evidence ID and a literal answer span, and allows an empty result when evidence is missing. A structured schema reduces formatting failures, not semantic errors.

**18. How are page citations generated?**  
The document hash and physical page are stored with every chunk. The model receives short evidence IDs; the server resolves each to an actual immutable quote and page, validates spans, and constructs citations itself. The LLM does not invent the physical page number.

**19. How do you detect hallucinated claims?**  
The v1.3 answer reader checks requested units, entities, relations, exact evidence ID and literal span; ambiguous cases get a separate extraction call to check agreement. The separate claim-verification API checks exact quotes, numbers and NLI for paraphrased claims. Exact quotations can still be irrelevant, and a second call to the same model can make correlated mistakes. The benchmark measures an unsupported-claim proxy, not true hallucination.

**20. Explain NLI.**  
Natural language inference classifies the relationship between a premise and hypothesis into entailment, contradiction or neutral. Here the source sentence is premise, the claim is hypothesis. A high entailment score allows a paraphrase through a configurable threshold; exact quotes bypass NLI.

**21. When does DocuMind refuse?**  
It refuses when no eligible passages or accepted claims exist, or when an explicit comparison misses support for a selected document. Refusal is a desired behavior for missing evidence but can also occur mistakenly when a model is too conservative.

**22. What is the difference between answer correctness and citation correctness?**  
A correct answer can cite the wrong source; a correct citation can accompany an irrelevant answer. I separately check expected answer strings, required gold pages, quote existence and citation precision, then inspect per-case failures.

**23. Explain Recall@K and MRR.**  
Recall@K measures the fraction of ground-truth relevant pages present in the first K distinct retrieved pages. Reciprocal rank is 1/position of the first relevant page (zero if absent); MRR averages it over answerable cases. Hit@K just checks at least one relevant page.

**24. Why measure hallucination and refusal separately?**  
Refusing everything has few emitted hallucinations but is not useful. Answering everything may increase coverage while fabricating facts. The benchmark reports a gold-page/quote-based unsupported-claim proxy and refusal accuracy separately. A true hallucination rate requires semantic/human claim labeling.

**25. What is the evaluation's biggest limitation?**  
The 20- and 50-case sets informed design; the fresh 100-question set was authored after freezing v1.3, but by the same assistant and using clean fictional documents. The final hybrid result is 69%, versus 92% development. Perfect recall does not imply correctness. I would obtain independent human annotations on diverse real-world documents, including long, mixed-layout, contradictory and multilingual inputs.

### Software engineering and deployment

**26. Why SQLite as well as FAISS?**  
FAISS efficiently searches numeric vectors but is not a transactional document metadata database. SQLite persists original PDFs, pages, offsets and vectors atomically. At startup the FAISS index is rebuilt from the persisted authoritative vectors, so a restart does not require re-embedding.

**27. How is consistency handled on document updates?**  
Content hashes deduplicate exact PDFs. A transaction writes all pages/chunks/vectors, then refreshes FAISS and BM25 under a service lock. Deletion cascades related records. Single-worker operation avoids multi-process stale indices; a larger system would use versioned snapshots or a managed vector service.

**28. Why separate FastAPI and Streamlit?**  
The frontend can change independently of the RAG service. FastAPI offers typed request validation, documented REST endpoints and clean integration testing; Streamlit is a fast Python UI for a portfolio. Real production UIs may use a different authenticated client.

**29. How did you test and handle errors?**  
Pytest unit tests cover cleaning, chunking, embeddings and verification; integration tests cover document lifecycle, persistence and API calls. Real OCR/table tests and separately opt-in neural model integration tests are included. The final package passed 97 non-neural tests; full Qwen benchmark measurements came from the student's laptop. Invalid PDFs/scope get explicit errors; model outages produce service-unavailable responses or fail-closed verification. I tested actual localhost UI/API and logged measured benchmarks.

**30. How would you scale and secure DocuMind?**  
Use authenticated per-user document namespaces, rate limits and upload scanning, asynchronous indexing jobs, persistent index snapshots or a scalable vector store, model caching/batching, query queues and detailed monitoring. Add encrypted storage and deletion/retention policy. For evaluation, add independent claim-level labels and calibrate thresholds on a validation split.
