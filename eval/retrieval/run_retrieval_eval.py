"""Retrieval eval: does guideline retrieval put an expected chunk near the top?

    python -m eval.retrieval.run_retrieval_eval [--questions eval/retrieval/questions.yaml] [--label baseline]
                                                [--out-dir eval/results] [--reranker MODEL_ID]

Runs every query in the owner-verified questions file against the venue's built guideline index (the same
`GuidelineStore.search` the reviewer uses; no LLM, no Ollama) and reports hit rate@1/@3/@4 and MRR, overall,
per venue and per query kind, with n, and the search time per query (after one untimed warm-up search per venue). Writes eval/results/retrieval_<YYYY-MM-DD>T<HHMM>_<label>.json; a run
never overwrites an earlier one. Refuses a questions file the owner has not verified.
Exit codes: 0 ok, 2 bad input (invalid or unverified file, unknown chunk id), 4 guideline index missing/stale.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src.config import VENUES

NOTE = "AI-drafted from the guideline chunks, owner-verified. The drafter saw the chunks, so hit rates may be optimistic."
KS = (1, 3, 4)  # 4 is the reviewer's top_k
_STOPWORDS = frozenset("a an and are as at be by can do does for from has have how if in is it its may must of on "
                       "or should that the their there these this to was what when which who will with".split())


class Query(BaseModel):
    id: str
    venue: Literal[VENUES]  # type: ignore[valid-type]
    kind: Literal["question", "excerpt"]
    query: str = Field(min_length=10)
    expected: list[str] = Field(min_length=1)
    source: str | None = None  # where an excerpt comes from (paper and section)

    @model_validator(mode="after")
    def _excerpt_has_source(self):
        if self.kind == "excerpt" and not self.source:
            raise ValueError(f"{self.id}: an excerpt needs a source (paper and section)")
        return self


class QuestionsFile(BaseModel):
    note: str
    verified_by_owner: bool
    queries: list[Query]

    @field_validator("note")
    @classmethod
    def _exact_note(cls, v: str) -> str:
        if v != NOTE:
            raise ValueError(f"note must read exactly: {NOTE!r}")
        return v

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [q.id for q in self.queries]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate query ids: {dupes}")
        return self


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def copied_runs(query: str, chunk_text: str) -> list[str]:
    """Three-word runs of the query (at least two of them content words) that also appear in the chunk."""
    q, c = _words(query), _words(chunk_text)
    chunk_runs = {tuple(c[i:i + 3]) for i in range(len(c) - 2)}
    out: list[str] = []
    for i in range(len(q) - 2):
        run = tuple(q[i:i + 3])
        if run in chunk_runs and sum(w not in _STOPWORDS for w in run) >= 2 and " ".join(run) not in out:
            out.append(" ".join(run))
    return out


def first_hit_rank(retrieved: list[str], expected: set[str]) -> int | None:
    return next((i for i, cid in enumerate(retrieved, start=1) if cid in expected), None)


def summarize(ranks: list[int | None], ks=KS) -> dict:
    n = len(ranks)
    out: dict = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = round(sum(r is not None and r <= k for r in ranks) / n, 4) if n else None
    out["mrr"] = round(sum(1 / r for r in ranks if r is not None) / n, 4) if n else None
    return out


def _fail(msg: str, code: int) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _free_path(out_dir: Path, stem: str) -> Path:
    path, n = out_dir / f"{stem}.json", 1
    while path.exists():
        n += 1
        path = out_dir / f"{stem}_{n}.json"
    return path


def _default_store_for(reranker: str | None = None):
    from dataclasses import replace

    from src.cli import default_deps
    from src.config import load_settings

    return default_deps(replace(load_settings(), reranker_model=reranker)).store_for


def main(argv: list[str] | None = None, store_for: Callable | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval.run_retrieval_eval")
    ap.add_argument("--questions", type=Path, default=Path("eval/retrieval/questions.yaml"))
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    ap.add_argument("--reranker", default=None, help="cross-encoder model id (default: none, the baseline)")
    args = ap.parse_args(argv)

    raw = args.questions.read_bytes()
    try:
        qf = QuestionsFile.model_validate(yaml.safe_load(raw))
    except (ValidationError, yaml.YAMLError) as e:
        return _fail(f"{args.questions}: {e}", 2)
    if not qf.verified_by_owner:
        return _fail(f"{args.questions} is not verified by the owner (verified_by_owner: false)", 2)

    from src.rag.store import IndexMissingError, StaleIndexError

    store_for = store_for or _default_store_for(args.reranker)
    try:
        stores = {v: store_for(v) for v in sorted({q.venue for q in qf.queries})}
    except (IndexMissingError, StaleIndexError) as e:
        return _fail(str(e), 4)
    unknown = [f"{q.id}: {e}" for q in qf.queries for e in q.expected if e not in stores[q.venue]]
    if unknown:
        return _fail("expected chunk ids not in the index: " + "; ".join(unknown), 2)

    for store in stores.values():  # load lazy models (embedder, reranker) before timing
        store.search("warm-up", 1)
    started = dt.datetime.now()
    rows = []
    for q in qf.queries:
        t0 = time.perf_counter()
        retrieved = [p.chunk.chunk_id for p in stores[q.venue].search(q.query, max(KS))]
        seconds = round(time.perf_counter() - t0, 4)
        rows.append({"id": q.id, "venue": q.venue, "kind": q.kind, "expected": q.expected,
                     "first_hit_rank": first_hit_rank(retrieved, set(q.expected)), "retrieved": retrieved,
                     "search_seconds": seconds})
    times = [r["search_seconds"] for r in rows]

    def group(key: str) -> dict:
        return {g: summarize([r["first_hit_rank"] for r in rows if r[key] == g])
                for g in sorted({r[key] for r in rows})}

    data = {
        "label": args.label,
        "note": NOTE,
        "started": started.isoformat(timespec="seconds"),
        "questions_file": args.questions.as_posix(),
        "questions_sha256": hashlib.sha256(raw).hexdigest(),
        "k_values": list(KS),
        "reranker": getattr(next(iter(stores.values()), None), "reranker_name", None),
        "indexes": {v: {k: s.manifest.get(k) for k in ("fingerprint", "embed_model", "count")}
                    for v, s in stores.items()},
        "search_seconds": {"mean": round(sum(times) / len(times), 4) if times else None,
                           "max": max(times) if times else None},
        "overall": summarize([r["first_hit_rank"] for r in rows]),
        "by_venue": group("venue"),
        "by_kind": group("kind"),
        "queries": rows,
    }
    path = _free_path(args.out_dir, f"retrieval_{started:%Y-%m-%dT%H%M}_{args.label}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    o = data["overall"]
    print(f"n={o['n']}  hit@1={o['hit@1']}  hit@3={o['hit@3']}  hit@4={o['hit@4']}  MRR={o['mrr']}")
    for v, s in data["by_venue"].items():
        print(f"  {v:5} n={s['n']}  hit@1={s['hit@1']}  hit@4={s['hit@4']}  MRR={s['mrr']}")
    print(f"wrote {path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
