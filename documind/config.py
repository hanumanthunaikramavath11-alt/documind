"""Typed, environment-driven configuration (no secrets in source)."""
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCUMIND_", env_file=".env",
                                      env_file_encoding="utf-8", extra="ignore")
    profile: Literal["standard", "offline"] = "standard"
    data_dir: Path = Path("data")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-MiniLM2-L6-H768"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_timeout: float = Field(120, gt=0)
    cpu_threads: int = Field(4, ge=1, le=16)
    chunk_words: int = Field(160, ge=20, le=240)
    overlap_words: int = Field(32, ge=0)
    candidate_k: int = Field(20, ge=1, le=100)
    top_k: int = Field(6, ge=1, le=12)
    semantic_threshold: float = Field(0.22, ge=0, le=1)
    reranker_threshold: float = Field(0.35, ge=0, le=1)
    lexical_threshold: float = Field(0.34, ge=0, le=1)
    evidence_relevance_threshold: float = Field(0.20, ge=0, le=1)
    evidence_top_n: int = Field(10, ge=3, le=24)
    answer_reader_top_n: int = Field(6, ge=2, le=12)
    answer_check_attempts: int = Field(2, ge=1, le=4)
    entailment_threshold: float = Field(0.85, ge=0, le=1)
    max_upload_mb: int = Field(25, ge=1, le=100)
    max_pages: int = Field(300, ge=1, le=1000)
    max_chunks: int = Field(12000, ge=1)
    max_files_per_upload: int = Field(10, ge=1, le=30)
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    ocr_dpi: int = Field(200, ge=72, le=300)
    ocr_min_chars: int = Field(25, ge=0)
    table_extraction: bool = True
    log_level: str = "INFO"

    @model_validator(mode="after")
    def validate_relationships(self):
        if self.overlap_words >= self.chunk_words:
            raise ValueError("overlap_words must be smaller than chunk_words")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        return self
