from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    method: str
    tables: int = 0
    warning: str = ""


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    pages: int
    title: str
    author: str
    chunks: int
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    document_name: str
    page: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    semantic: float
    bm25: float
    rank_score: float
    relevance: float = 0.0


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    quote: str


@dataclass(frozen=True)
class Claim:
    text: str
    evidence: list[Evidence]


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    document_id: str
    document_name: str
    page: int
    quote: str
    passage: str
    start: int
    end: int


@dataclass(frozen=True)
class VerifiedClaim:
    text: str
    status: str
    reason: str
    citations: list[Citation]
    entailment: float | None = None


@dataclass
class Answer:
    question: str
    resolved_question: str
    answer: str
    refused: bool
    claims: list[VerifiedClaim]
    rejected_claims: list[VerifiedClaim]
    retrieved: list[Hit]
    latency_ms: float
    mode: str
    profile: str
    generation_trace: list[dict] = field(default_factory=list)
