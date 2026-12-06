"""Runtime settings for the reviewer (local Ollama + llama3, 8k context)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

VENUES: tuple[str, ...] = ("ieee", "acm", "arr")


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://localhost:11434"
    model: str = "llama3"
    num_ctx: int = 8192
    output_reserve_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 42
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    checklist_dir: Path = Path("data/guidelines/checklists")
    raw_dir: Path = Path("data/guidelines/raw")
    vector_dir: Path = Path("data/vector_store")
    section_token_budget: int = 2500
    top_k: int = 4
    max_checks_per_call: int = 4  # compliance checks per LLM call; larger sets are batched
    # Failure handling. The slowest llama3 section in the 2026-12-05 eval averaged 194 s per call.
    llm_timeout_s: float = 600.0          # per Ollama request
    llm_attempts: int = 2                 # attempts per section with the main model (timeouts, dropped connections)
    llm_retry_wait_s: float = 2.0         # wait before the first retry
    fallback_model: str | None = None     # e.g. "qwen2.5:7b": used for a section's last attempt
    # Cross-encoder reranking of the FAISS candidates; on by default (owner, 2026-12-05, after the retrieval
    # eval: excerpt hit@4 0.444 -> 0.778). REVIEWER_RERANKER_MODEL=none turns it off.
    reranker_model: str | None = "cross-encoder/ms-marco-MiniLM-L6-v2"
    rerank_candidates: int = 20


def load_settings() -> Settings:
    """Defaults, overridable with REVIEWER_OLLAMA_URL, REVIEWER_MODEL, REVIEWER_FALLBACK_MODEL and
    REVIEWER_RERANKER_MODEL."""
    settings = Settings()
    overrides = {}
    if url := os.environ.get("REVIEWER_OLLAMA_URL"):
        overrides["ollama_url"] = url
    if model := os.environ.get("REVIEWER_MODEL"):
        overrides["model"] = model
    if fallback := os.environ.get("REVIEWER_FALLBACK_MODEL"):
        overrides["fallback_model"] = fallback
    if "REVIEWER_RERANKER_MODEL" in os.environ:
        reranker = os.environ["REVIEWER_RERANKER_MODEL"].strip()
        overrides["reranker_model"] = None if reranker.lower() in ("", "none", "off") else reranker
    return replace(settings, **overrides)
