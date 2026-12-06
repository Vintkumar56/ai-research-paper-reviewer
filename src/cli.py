"""Command line: `python -m src.cli review PAPER --venue arr` and `python -m src.cli doctor`.

Exit codes: 0 ok, 2 bad input, 3 Ollama unavailable, 4 guideline index missing/stale.
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from dataclasses import replace
from pathlib import Path

from src.config import VENUES, Settings, load_settings
from src.graph.build import build_graph, stream_review
from src.graph.deps import GraphDeps
from src.llm.client import OllamaUnavailableError, check_ollama, make_llm
from src.parsing.extract import ExtractionError
from src.rag.checklist import load_checklist
from src.rag.corpus import corpus_fingerprint, load_corpus
from src.rag.embedder import MiniLMEmbedder
from src.rag.reranker import CrossEncoderReranker
from src.rag.store import GuidelineStore, IndexMissingError, StaleIndexError
from src.report import timing_summary


def default_deps(settings: Settings) -> GraphDeps:
    embedder = MiniLMEmbedder(settings.embed_model)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None

    @functools.lru_cache(maxsize=None)
    def store_for(venue: str) -> GuidelineStore:
        fp = corpus_fingerprint(load_corpus(venue, settings), embedder.name)
        return GuidelineStore.load(venue, settings.vector_dir, embedder, expected_fingerprint=fp,
                                   reranker=reranker, rerank_candidates=settings.rerank_candidates)

    @functools.lru_cache(maxsize=None)
    def checklist_for(venue: str):
        return load_checklist(venue, settings.checklist_dir)

    fallback = make_llm(settings, settings.fallback_model) if settings.fallback_model else None
    return GraphDeps(settings=settings, llm=make_llm(settings), store_for=store_for, checklist_for=checklist_for,
                     fallback_llm=fallback)


def _fail(msg: str, code: int) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _progress_line(chunk: dict, t0: float) -> str | None:
    elapsed = f"[{time.perf_counter() - t0:7.1f}s]"
    if chunk["type"] == "custom":
        d = chunk["data"]
        return f"{elapsed} {d.get('node', ''):15} {d.get('section', '')}: {d.get('status', '')}"
    if chunk["type"] == "updates":
        lines = []
        for node, update in chunk["data"].items():
            label = ""
            if node == "review_section" and update and update.get("outcomes"):
                o = update["outcomes"][0]
                label = o.section.label + (f"  ({len(o.errors)} LLM error(s))" if o.errors else "")
            lines.append(f"{elapsed} {node:15} {label}  done".rstrip())
        return "\n".join(lines)
    return None


def _review(args, settings: Settings) -> int:
    path = Path(args.paper)
    if not path.is_file():
        return _fail(f"file not found: {path}", 2)
    try:
        check_ollama(settings)
        deps = default_deps(settings)
        deps.store_for(args.venue)  # fail fast on a missing/stale index
        graph = build_graph(deps)
        t0 = time.perf_counter()
        final = {}
        for chunk in stream_review(graph, str(path), args.venue):
            if chunk["type"] == "values":
                final = chunk["data"]
                continue
            line = _progress_line(chunk, t0)
            if line:
                print(line, flush=True)
    except OllamaUnavailableError as e:
        return _fail(str(e), 3)
    except (IndexMissingError, StaleIndexError) as e:
        return _fail(str(e), 4)
    except ExtractionError as e:
        return _fail(str(e), 2)

    score = final["score"]
    print(f"\nOverall: {score.overall.score if score.overall.score is not None else 'n/a'}"
          f" ({score.overall.passed_weight}/{score.overall.applicable_weight} weighted points; "
          f"{len(score.unverified)} unverified, {len(score.not_applicable)} n/a)")
    timings = final.get("timings", [])
    run = timing_summary(timings, time.perf_counter() - t0)
    print("\nTimings (step seconds add up to wall clock; retrieval and lock wait can overlap other steps "
          "and are not added):")
    print(f"  {'step':15} {'item':40} {'seconds':>9} {'retrieval':>10} {'lock wait':>10} {'LLM calls':>10}")
    for t in timings:
        print(f"  {t.node:15} {t.label[:40]:40} {t.seconds:8.1f}s {t.retrieval_s:9.1f}s {t.lock_wait:9.1f}s "
              f"{t.llm_calls:10d}")
    print(f"  {'sum of steps':56} {run['steps_seconds']:8.1f}s {run['retrieval_seconds']:9.1f}s "
          f"{run['lock_wait_seconds']:9.1f}s {run['llm_calls']:10d}")
    print(f"  {'overhead (scheduling, non-overlapped retrieval)':56} {run['overhead_seconds']:8.1f}s")
    print(f"  {'wall clock':56} {run['wall_seconds']:8.1f}s")
    final["report_json"]["run"] = run
    report_md = final["report_markdown"] + (
        f"\nWall clock: {run['wall_seconds']} s = steps {run['steps_seconds']} s + overhead "
        f"{run['overhead_seconds']} s; {run['llm_calls']} LLM calls.\n")
    if args.out_md:
        Path(args.out_md).write_text(report_md, encoding="utf-8")
        print(f"\nWrote {args.out_md}")
    if args.out_json:
        import json

        Path(args.out_json).write_text(json.dumps(final["report_json"], indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.out_json}")
    return 0


def _doctor(settings: Settings) -> int:
    ok = True
    try:
        check_ollama(settings)
        print(f"[ok]   Ollama at {settings.ollama_url} with model '{settings.model}'")
    except OllamaUnavailableError as e:
        ok = False
        print(f"[FAIL] {e}")
    if settings.fallback_model:
        try:
            check_ollama(replace(settings, model=settings.fallback_model))
            print(f"[ok]   fallback model '{settings.fallback_model}'")
        except OllamaUnavailableError as e:
            ok = False
            print(f"[FAIL] fallback model: {e}")
    deps = default_deps(settings)
    for venue in VENUES:
        try:
            store = deps.store_for(venue)
            print(f"[ok]   {venue} index: {store.manifest['count']} chunks, built {store.manifest['built_at']}")
        except (IndexMissingError, StaleIndexError) as e:
            ok = False
            print(f"[FAIL] {e}")
    if settings.reranker_model:
        print(f"[info] reranker: {settings.reranker_model} on CPU over the top {settings.rerank_candidates} FAISS "
              "candidates (turn off with REVIEWER_RERANKER_MODEL=none)")
    else:
        print("[info] reranker: off (FAISS ranking only); unset REVIEWER_RERANKER_MODEL to turn it on")
    import torch

    print(f"[info] embeddings on CPU (torch {torch.__version__}); LLM on Ollama")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="python -m src.cli", description="Local guideline-grounded paper reviewer")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("review", help="review one paper")
    r.add_argument("paper")
    r.add_argument("--venue", choices=VENUES, required=True)
    r.add_argument("--out-md")
    r.add_argument("--out-json")
    sub.add_parser("doctor", help="check Ollama, model and guideline indexes")
    args = ap.parse_args(argv)
    settings = load_settings()
    if args.command == "review":
        return _review(args, settings)
    return _doctor(settings)


if __name__ == "__main__":
    raise SystemExit(main())
