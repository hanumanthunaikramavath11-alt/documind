"""FAISS cosine retrieval + BM25 + reciprocal rank fusion + cross-encoder."""
import math
from collections import Counter
from dataclasses import replace

from rank_bm25 import BM25Okapi

from .config import Settings
from .lexical import coverage, stem, tokens, STOP
from .models import Embedder, Reranker
from .store import VectorStore
from .types import Hit


def lex_tokens(text: str) -> list[str]:
    return [stem(w) for w in tokens(text) if w not in STOP]


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker,
                 settings: Settings):
        self.store, self.embedder, self.reranker, self.settings = store, embedder, reranker, settings
        self.rebuild()

    def rebuild(self):
        corpus = [lex_tokens(c.text) or ["_empty_"] for c in self.store.chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None
        if self.bm25:
            # Positive Robertson IDF avoids negative (and misleading) scores in tiny corpora.
            frequencies = Counter(word for counts in self.bm25.doc_freqs for word in counts)
            for word in self.bm25.idf:
                df = frequencies[word]
                self.bm25.idf[word] = math.log(1 + (len(corpus) - df + 0.5) / (df + 0.5))

    def retrieve(self, question: str, document_ids: list[str] | None = None,
                 mode: str = "hybrid", k: int | None = None,
                 compare: bool = False) -> list[Hit]:
        if not self.store.chunks:
            return []
        if mode not in {"hybrid", "semantic"}:
            raise ValueError("Unknown retrieval mode")
        k = k or self.settings.top_k
        allowed = set(document_ids) if document_ids is not None else None
        indices = [i for i, chunk in enumerate(self.store.chunks)
                   if allowed is None or chunk.document_id in allowed]
        if not indices:
            return []
        scores = self.store.similarities(self.embedder.encode([question])[0])
        bm = self.bm25.get_scores(lex_tokens(question))
        # For comparisons reserve slots per selected document; avoid one source dominating.
        groups = [indices]
        if compare:
            groups = [[i for i in indices if self.store.chunks[i].document_id == d]
                      for d in dict.fromkeys(self.store.chunks[i].document_id for i in indices)]
        results = []
        for group in groups:
            dense = sorted(group, key=lambda i: (-scores[i], i))
            sparse = sorted((i for i in group if bm[i] > 0), key=lambda i: (-bm[i], i))
            if mode == "semantic":
                hits = [Hit(self.store.chunks[i], scores[i], float(bm[i]), scores[i],
                            coverage(question, self.store.chunks[i].text))
                        for i in dense[:k]]
            else:
                rrf: dict[int, float] = {}
                for ranking in (dense, sparse):
                    for rank, i in enumerate(ranking[:self.settings.candidate_k], 1):
                        rrf[i] = rrf.get(i, 0.0) + 1 / (60 + rank)
                ordered = sorted(rrf, key=lambda i: (-rrf[i], i))[:self.settings.candidate_k]
                hits = [Hit(self.store.chunks[i], scores[i], float(bm[i]), rrf[i]) for i in ordered]
                relevance = self.reranker.scores(question, hits)
                hits = [replace(h, relevance=r) for h, r in zip(hits, relevance)]
                hits.sort(key=lambda h: (-h.relevance, -h.rank_score, h.chunk.id))
            results.append(hits)
        if not compare:
            return results[0][:k]
        # Round-robin results so each selected document is represented before extras.
        return [hits[i] for i in range(k) for hits in results if i < len(hits)][:max(k, len(results))]
