"""Per-venue FAISS index (inner product on L2-normalized vectors = cosine similarity)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from src.rag.corpus import GuidelineChunk, corpus_fingerprint
from src.rag.embedder import Embedder
from src.rag.reranker import Reranker


class RetrievedPassage(BaseModel):
    chunk: GuidelineChunk
    score: float


class IndexMissingError(RuntimeError):
    pass


class StaleIndexError(RuntimeError):
    pass


def _rebuild_hint(venue: str) -> str:
    return f"Run: python scripts\\build_index.py --venue {venue}"


def build_index(venue: str, chunks: list[GuidelineChunk], embedder: Embedder, vector_dir: Path) -> Path:
    out = Path(vector_dir) / venue
    out.mkdir(parents=True, exist_ok=True)
    vecs = np.ascontiguousarray(embedder.encode([c.text for c in chunks]), dtype="float32")
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    # serialize to bytes and write with Python I/O (avoids C++ path handling on Windows)
    (out / "index.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    (out / "chunks.json").write_text(
        json.dumps([c.model_dump() for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    manifest = {
        "venue": venue, "embed_model": embedder.name, "dim": int(vecs.shape[1]), "count": len(chunks),
        "fingerprint": corpus_fingerprint(chunks, embedder.name),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return out


class GuidelineStore:
    def __init__(self, venue: str, index, chunks: list[GuidelineChunk], embedder: Embedder, manifest: dict,
                 reranker: Reranker | None = None, rerank_candidates: int = 20):
        self.venue = venue
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.manifest = manifest
        self._index = index
        self._chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}
        self._embedder = embedder

    @classmethod
    def load(cls, venue: str, vector_dir: Path, embedder: Embedder,
             expected_fingerprint: str | None = None, reranker: Reranker | None = None,
             rerank_candidates: int = 20) -> "GuidelineStore":
        folder = Path(vector_dir) / venue
        files = [folder / n for n in ("index.faiss", "chunks.json", "manifest.json")]
        if not all(f.exists() for f in files):
            raise IndexMissingError(f"No guideline index for '{venue}' in {folder}. {_rebuild_hint(venue)}")
        manifest = json.loads(files[2].read_text(encoding="utf-8"))
        if manifest.get("embed_model") != embedder.name:
            raise StaleIndexError(
                f"Index for '{venue}' was built with '{manifest.get('embed_model')}', not '{embedder.name}'. "
                f"{_rebuild_hint(venue)}"
            )
        if expected_fingerprint is not None and manifest.get("fingerprint") != expected_fingerprint:
            raise StaleIndexError(
                f"Guideline index for '{venue}' is out of date (checklist or raw documents changed). "
                f"{_rebuild_hint(venue)}"
            )
        index = faiss.deserialize_index(np.frombuffer(files[0].read_bytes(), dtype="uint8"))
        chunks = [GuidelineChunk.model_validate(c) for c in json.loads(files[1].read_text(encoding="utf-8"))]
        return cls(venue, index, chunks, embedder, manifest, reranker, rerank_candidates)

    @property
    def reranker_name(self) -> str | None:
        return self.reranker.name if self.reranker is not None else None

    def search(self, query: str, k: int) -> list[RetrievedPassage]:
        """Top-k passages by cosine similarity; with a reranker, the top `rerank_candidates` (at least k) by
        cosine are reordered by the reranker and `score` is the reranker's score."""
        n = k if self.reranker is None else max(k, self.rerank_candidates)
        q = np.ascontiguousarray(self._embedder.encode([query]), dtype="float32")
        faiss.normalize_L2(q)
        scores, ids = self._index.search(q, min(n, len(self._chunks)))
        hits = [RetrievedPassage(chunk=self._chunks[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        if self.reranker is None:
            return hits
        new = self.reranker.score(query, [h.chunk.text for h in hits])
        ranked = sorted(zip(new, range(len(hits))), key=lambda t: (-t[0], t[1]))  # stable on ties
        return [RetrievedPassage(chunk=hits[i].chunk, score=s) for s, i in ranked[:k]]

    def get(self, chunk_id: str) -> GuidelineChunk:
        return self._by_id[chunk_id]

    def __contains__(self, chunk_id: str) -> bool:
        return chunk_id in self._by_id
