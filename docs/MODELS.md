# CPU model configuration

The neural profile downloads weights on first use (or via `python -m scripts.preload_models`). The project does not ship weights. Default model identifiers and the revisions observed in the validation environment:

| Purpose | Model | Observed revision |
|---|---|---|
| Bi-encoder | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 | 233902d25c440f23af6f7d6e94d2946bac0bee0a |
| Natural language inference | cross-encoder/nli-MiniLM2-L6-H768 | b95119ce93d3e065de6214e38cd4a97b0f2f2c6d |
| LLM | qwen2.5:1.5b (Ollama 0.6.8) | observed manifest digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b |

The downloaded Qwen model blob was approximately 986 MB. HF cached models together were approximately 491 MB in the validation environment; disk footprint may vary with cache format and additional files. Exact model tags can change over time. For stronger reproducibility, use local paths to a pinned downloaded model snapshot as configured embedding/reranker/NLI model paths and retain its cached weights; recreate the index if weights or chunking change.

No model or its weights was trained from scratch by this project. It orchestrates pretrained models for retrieval, ranking, text generation and entailment inference. Review each external model and library's license before redistribution/deployment.
