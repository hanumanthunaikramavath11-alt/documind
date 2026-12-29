"""Application orchestration and conservative RAG policy."""
import logging
import re
import threading
import time
from dataclasses import replace

from .config import Settings
from .answering import VerifiedAnswerGenerator
from .lexical import coverage, keywords, sentences
from .models import Entailment, HashEmbedder, ModelUnavailable, OllamaGenerator, Reranker, SentenceEmbedder
from .pdf import chunk_pages, extract_pdf
from .retrieval import Retriever
from .store import VectorStore
from .types import Answer, Claim, Document, Evidence, Hit, VerifiedClaim
from .verification import Verifier, compact

log = logging.getLogger(__name__)
REFUSAL = "I could not find sufficient verified evidence in the selected documents to answer this question."


def resolve_question(question: str, history: list[str] | None) -> str:
    """Conservative local coreference heuristic; only prior user questions, not model claims."""
    q = question.strip()
    if not history:
        return q
    if re.search(r"\b(it|its|they|their|them|that|those|this|same|former|latter)\b", q, re.I) or re.match(
            r"^(and|also|what about|how about)\b", q, re.I):
        return f"{q}\nPrevious question for reference: {history[-1][:500]}"
    return q


def extract_claims(question: str, hits: list[Hit], compare: bool, minimum: float) -> list[Claim]:
    """Offline demonstration: quote the highest-coverage source sentences exactly."""
    candidates = []
    for rank, hit in enumerate(hits):
        for sentence in sentences(hit.chunk.text):
            value = coverage(question, sentence)
            if value >= minimum and keywords(question) & keywords(sentence):
                candidates.append((value, -rank, sentence, hit.chunk))
    candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
    chosen, seen, documents = [], set(), set()
    for _, _, text, chunk in candidates:
        if text in seen or (compare and chunk.document_id in documents):
            continue
        chosen.append(Claim(text, [Evidence(chunk.id, text)]))
        seen.add(text)
        documents.add(chunk.document_id)
        if not compare or len(chosen) >= 8:
            break
    return chosen


class DocuMind:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.embedder = HashEmbedder() if settings.profile == "offline" else SentenceEmbedder(settings)
        signature = f"{self.embedder.signature}|words={settings.chunk_words}|overlap={settings.overlap_words}"
        self.store = VectorStore(settings.data_dir, signature, settings.cpu_threads)
        self.retriever = Retriever(self.store, self.embedder, Reranker(settings), settings)
        self.verifier = Verifier(settings, Entailment(settings))
        self.generator = VerifiedAnswerGenerator(settings, self.retriever.reranker)

    def ingest(self, name: str, raw: bytes) -> tuple[Document, bool]:
        with self.lock:
            document, pages = extract_pdf(raw, name, self.settings)
            existing = self.store.get_document(document.id)
            if existing:
                return existing, True
            chunks = chunk_pages(document, pages, self.settings)
            if not chunks:
                raise ValueError("No usable text extracted; enable OCR or upload a text-based PDF")
            if len(self.store.chunks) + len(chunks) > self.settings.max_chunks:
                raise ValueError("Index chunk limit exceeded")
            vectors = self.embedder.encode([c.text for c in chunks])
            document = replace(document, chunks=len(chunks))
            self.store.add(document, pages, chunks, vectors, raw)
            self.retriever.rebuild()
            log.info("Indexed %s pages, %s chunks", document.pages, len(chunks))
            return document, False

    def delete(self, doc_id: str) -> bool:
        with self.lock:
            result = self.store.delete(doc_id)
            self.retriever.rebuild()
            return result

    def _validate_docs(self, ids: list[str] | None, compare: bool) -> list[str] | None:
        existing = {d.id for d in self.store.documents()}
        if ids is not None:
            ids = list(dict.fromkeys(ids))
            if not set(ids) <= existing:
                raise ValueError("An explicitly selected document does not exist")
        if compare:
            count = len(ids) if ids is not None else len(existing)
            if not 2 <= count <= 8:
                raise ValueError("Comparison requires 2–8 documents")
        return ids

    def ask(self, question: str, *, document_ids: list[str] | None = None,
            history: list[str] | None = None, compare: bool = False,
            mode: str = "hybrid", extractive: bool = False) -> Answer:
        started = time.perf_counter()
        with self.lock:
            document_ids = self._validate_docs(document_ids, compare)
            resolved = resolve_question(question, history)
            hits = self.retriever.retrieve(resolved, document_ids, mode, compare=compare)
            # Baseline and improved use the same verification policy, isolating retrieval.
            # Neural gates are heuristic, not calibrated confidence probabilities.
            if self.settings.profile == "offline" or extractive:
                eligible = [h for h in hits if coverage(resolved, h.chunk.text) >= self.settings.lexical_threshold]
            else:
                # Score complete evidence units inside the retrieved pages.
                # Chunk-level thresholds can discard the only relevant sentence
                # when a long page contains many unrelated facts.
                eligible = hits
            claims: list[Claim] = []
            trace = []
            if eligible:
                if self.settings.profile == "offline" or extractive:
                    claims = extract_claims(resolved, eligible, compare, self.settings.lexical_threshold)
                elif compare:
                    # Small models may omit a source when all documents share one prompt.
                    # Generate one local answer per selected document, then enforce coverage.
                    for doc_id in dict.fromkeys(h.chunk.document_id for h in eligible):
                        local_hits = [h for h in eligible if h.chunk.document_id == doc_id]
                        scoped = (f"{resolved}\nAnswer for the document {local_hits[0].chunk.document_name} only.")
                        claims.extend(self.generator.generate(scoped, local_hits))
                        trace.extend(self.generator.last_trace)
                else:
                    claims = self.generator.generate(resolved, eligible)
                    trace.extend(self.generator.last_trace)
            accepted, rejected = [], []
            for claim in claims:
                verified = self.verifier.verify(claim, eligible)
                if verified.status == "supported":
                    accepted.append(verified)
                    continue
                # Try narrowly scoped repair, never pass the original unverified output.
                if self.settings.profile == "standard" and not extractive:
                    repaired = self.verifier.repair_citation(claim, verified, eligible)
                    if repaired:
                        accepted.append(repaired)
                        continue
                    recovered = self._recover_frequency_echo(question, claim, verified, eligible)
                    if recovered:
                        accepted.append(recovered)
                        rejected.append(verified)  # The echoed question remains withheld.
                        continue
                rejected.append(verified)
            if compare:
                expected = set(document_ids if document_ids is not None else
                               [d.id for d in self.store.documents()])
                covered = {c.document_id for v in accepted for c in v.citations}
                if not expected <= covered:
                    accepted = []  # Do not present a partial comparison as complete.
            lines = []
            for v in accepted:
                sources = list(dict.fromkeys(f"{c.document_name}, p. {c.page}" for c in v.citations))
                # Quote-first presentation: small LLMs sometimes generate a supported but
                # incomplete phrase (e.g. "battery capacity"). Include the complete verified
                # evidence sentence instead of hiding the actual fact behind an expander.
                quotes = list(dict.fromkeys(c.quote for c in v.citations))
                evidence_text = " ".join(quotes)
                display = v.text if compact(v.text) == compact(evidence_text) else evidence_text
                lines.append(f"{compact(display)} [{'; '.join(sources)}]")
            return Answer(question, resolved, "\n\n".join(lines) if lines else REFUSAL,
                          not bool(lines), accepted, rejected, hits,
                          round((time.perf_counter() - started) * 1000, 2), mode,
                          self.settings.profile + ("+extractive" if extractive else ""), trace)

    def _recover_frequency_echo(self, question: str, claim: Claim, result: VerifiedClaim,
                                hits: list[Hit]) -> VerifiedClaim | None:
        """Recover a literal frequency answer when the small LLM echoes the question.

        Requires an already validated source ID/quote, exact echo, explicit
        recurrence language, strong lexical and neural relevance, and quote verification.
        Other echoed questions remain refusals.
        """
        if (not re.match(r"^how\s+(?:often|frequently)\b", question.strip(), re.I)
                or compact(claim.text).casefold().rstrip("?") != compact(question).casefold().rstrip("?")
                or len(result.citations) != 1):
            return None
        c = result.citations[0]
        if (coverage(question, c.quote) < max(0.5, self.settings.lexical_threshold)
                or not re.search(r"\b(?:every|each)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
                                 r"\s+(?:second|minute|hour|day|week|month|year)s?\b", c.quote, re.I)):
            return None
        hit = next((h for h in hits if h.chunk.id == c.chunk_id), None)
        if hit is None:
            return None
        try:
            score = self.retriever.reranker.scores(question, [replace(hit, chunk=replace(hit.chunk, text=c.quote))])[0]
        except ModelUnavailable:
            return None
        if score < max(0.8, self.settings.reranker_threshold):
            return None
        recovered = self.verifier.verify(Claim(c.quote, [Evidence(c.chunk_id, c.quote)]), hits)
        return replace(recovered, reason="Exact source quotation recovered from frequency question echo") \
            if recovered.status == "supported" else None

    def verify_claim(self, text: str, document_ids: list[str] | None = None) -> VerifiedClaim:
        with self.lock:
            ids = self._validate_docs(document_ids, False)
            hits = self.retriever.retrieve(text, ids)
            candidates = [(coverage(text, s), s, h.chunk.id)
                          for h in hits for s in sentences(h.chunk.text)]
            candidates.sort(reverse=True)
            best: VerifiedClaim | None = None
            for overlap, sentence, chunk_id in candidates[:12]:
                if overlap < self.settings.lexical_threshold:
                    continue
                result = self.verifier.verify(Claim(text, [Evidence(chunk_id, sentence)]), hits)
                if result.status == "supported":
                    return result
                if best is None or (result.entailment or 0) > (best.entailment or 0):
                    best = result
            return best or VerifiedClaim(text, "unsupported", "No sufficiently relevant evidence found", [])
