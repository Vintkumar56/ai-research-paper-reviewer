"""Build the per-venue FAISS guideline indexes.

Usage (repo root):  python scripts\\build_index.py --venue all
The first run downloads sentence-transformers/all-MiniLM-L6-v2 (~90 MB) to the Hugging Face cache.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import VENUES, load_settings  # noqa: E402
from src.rag.corpus import corpus_fingerprint, load_corpus  # noqa: E402
from src.rag.embedder import MiniLMEmbedder  # noqa: E402
from src.rag.store import build_index  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build guideline indexes")
    ap.add_argument("--venue", choices=[*VENUES, "all"], default="all")
    args = ap.parse_args(argv)
    settings = load_settings()
    embedder = MiniLMEmbedder(settings.embed_model)
    for venue in VENUES if args.venue == "all" else (args.venue,):
        t0 = time.perf_counter()
        chunks = load_corpus(venue, settings)
        out = build_index(venue, chunks, embedder, settings.vector_dir)
        n_official = sum(c.kind == "official" for c in chunks)
        print(f"{venue}: {len(chunks)} chunks ({n_official} official), "
              f"fingerprint {corpus_fingerprint(chunks, embedder.name)[:12]}, "
              f"{time.perf_counter() - t0:.1f}s -> {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
