"""Optional second-stage reranking of FAISS candidates with a cross-encoder (CPU; the GPU is left to Ollama)."""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Lazy wrapper around a sentence-transformers CrossEncoder, e.g. cross-encoder/ms-marco-MiniLM-L6-v2
    (Apache-2.0). Scores each (query, passage) pair jointly; higher is more relevant."""

    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            import os

            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name, device="cpu")
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self._load().predict([(query, t) for t in texts], convert_to_numpy=True)
        return [float(s) for s in scores]
