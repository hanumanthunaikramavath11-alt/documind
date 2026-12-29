"""SQLite is the authoritative persistent store. FAISS is rebuilt from durable vectors.

A single API process owns the index. Writes use transactions and an in-process mutex
at the service level. No pickle, arbitrary paths, or model mixing.
"""
import json
from contextlib import contextmanager
import sqlite3
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .types import Chunk, Document, Page


class VectorStore:
    def __init__(self, root: Path, signature: str, threads: int = 4):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "index.sqlite3"
        self.signature = signature
        self.chunks: list[Chunk] = []
        self.index = None
        faiss.omp_set_num_threads(threads)
        with self._connect() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, metadata TEXT NOT NULL, pdf BLOB NOT NULL);
              CREATE TABLE IF NOT EXISTS pages (
                doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
                number INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(doc_id, number));
              CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
                payload TEXT NOT NULL, vector BLOB NOT NULL);
              CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
            """)
            saved = db.execute("SELECT value FROM config WHERE key='embedding'").fetchone()
            if saved and saved[0] != signature:
                if db.execute("SELECT count(*) FROM documents").fetchone()[0]:
                    raise ValueError("Index uses a different embedding model/profile/chunk configuration. Use a separate data_dir or re-index documents.")
            db.execute("INSERT OR REPLACE INTO config VALUES('embedding',?)", (signature,))
        self.reload()

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                yield db
        finally:
            db.close()

    def reload(self) -> None:
        with self._connect() as db:
            rows = db.execute("SELECT payload,vector FROM chunks ORDER BY id").fetchall()
        chunks = [Chunk(**json.loads(payload)) for payload, _ in rows]
        index = None
        if rows:
            vectors = np.stack([np.frombuffer(v, dtype="<f4") for _, v in rows])
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.chunks, self.index = chunks, index

    def documents(self) -> list[Document]:
        with self._connect() as db:
            return [Document(**json.loads(r[0])) for r in db.execute(
                "SELECT metadata FROM documents ORDER BY rowid")]

    def get_document(self, doc_id: str) -> Document | None:
        with self._connect() as db:
            row = db.execute("SELECT metadata FROM documents WHERE id=?", (doc_id,)).fetchone()
        return Document(**json.loads(row[0])) if row else None

    def pdf(self, doc_id: str) -> bytes | None:
        with self._connect() as db:
            row = db.execute("SELECT pdf FROM documents WHERE id=?", (doc_id,)).fetchone()
        return row[0] if row else None

    def page(self, doc_id: str, number: int) -> Page | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM pages WHERE doc_id=? AND number=?",
                             (doc_id, number)).fetchone()
        return Page(**json.loads(row[0])) if row else None

    def add(self, doc: Document, pages: list[Page], chunks: list[Chunk],
            vectors: np.ndarray, raw: bytes) -> None:
        if len(chunks) != len(vectors) or not len(chunks):
            raise ValueError("Cannot index empty or mismatched vectors")
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding matrix")
        if self.index is not None and self.index.d != vectors.shape[1]:
            raise ValueError("Embedding dimension mismatch")
        with self._connect() as db:
            db.execute("INSERT INTO documents VALUES(?,?,?)", (doc.id, json.dumps(asdict(doc)), raw))
            db.executemany("INSERT INTO pages VALUES(?,?,?)",
                           [(doc.id, p.number, json.dumps(asdict(p))) for p in pages])
            db.executemany("INSERT INTO chunks VALUES(?,?,?,?)", [
                (c.id, doc.id, json.dumps(asdict(c)),
                 np.asarray(v, dtype="<f4").tobytes()) for c, v in zip(chunks, vectors)])
        self.reload()

    def delete(self, doc_id: str) -> bool:
        with self._connect() as db:
            result = db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            changed = result.rowcount > 0
        if changed:
            self.reload()
        return changed

    def similarities(self, vector: np.ndarray) -> dict[int, float]:
        if self.index is None:
            return {}
        vector = np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32)
        if self.index.d != vector.shape[1]:
            raise ValueError("Query embedding dimension mismatch")
        scores, ids = self.index.search(vector, len(self.chunks))
        return {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}
