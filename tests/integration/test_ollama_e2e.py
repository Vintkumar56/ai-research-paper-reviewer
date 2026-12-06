"""End-to-end run with the real llama3 on Ollama and a real MiniLM ARR index.

Skipped when Ollama is not running. Asserts structure only, never specific findings: the model's
judgments are what the owner-run eval (eval/run_eval.py) measures.
Run: python -m pytest -m ollama -v -s   (-s shows the timings table)
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import load_settings
from src.graph.build import build_graph, run_review
from src.graph.deps import GraphDeps
from src.llm.client import OllamaUnavailableError, check_ollama, make_llm
from src.llm.schemas import quote_in_text
from src.rag.checklist import load_checklist
from src.rag.corpus import load_corpus
from src.rag.embedder import MiniLMEmbedder
from src.rag.store import GuidelineStore, build_index
from src.report import timing_summary
from src.scoring.score import compute_score

pytestmark = pytest.mark.ollama

MINI_PAPER = Path("tests/fixtures/mini_paper.md")
VENUE = "arr"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    settings = load_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailableError as e:
        pytest.skip(str(e))
    settings = replace(settings, vector_dir=tmp_path_factory.mktemp("vectors"))
    embedder = MiniLMEmbedder(settings.embed_model)
    build_index(VENUE, load_corpus(VENUE, settings), embedder, settings.vector_dir)
    store = GuidelineStore.load(VENUE, settings.vector_dir, embedder)
    checklist = load_checklist(VENUE, settings.checklist_dir)
    deps = GraphDeps(settings=settings, llm=make_llm(settings),
                     store_for=lambda venue: store, checklist_for=lambda venue: checklist)
    t0 = time.perf_counter()
    state = run_review(build_graph(deps), str(MINI_PAPER), VENUE)
    wall = time.perf_counter() - t0
    _print_timings(state.get("timings", []), wall, settings.model)
    return state


def _print_timings(timings, wall: float, model: str) -> None:
    s = timing_summary(timings, wall)
    print(f"\nReal run on {MINI_PAPER.name}, venue {VENUE}, model {model} (n = 1):")
    print(f"  {'step':15} {'item':40} {'seconds':>9} {'lock wait':>10} {'LLM calls':>10}")
    for t in timings:
        print(f"  {t.node:15} {t.label[:40]:40} {t.seconds:8.1f}s {t.lock_wait:9.1f}s {t.llm_calls:10d}")
    print(f"  {'sum of steps':56} {s['steps_seconds']:8.1f}s {s['lock_wait_seconds']:9.1f}s {s['llm_calls']:10d}")
    print(f"  {'overhead':56} {s['overhead_seconds']:8.1f}s")
    print(f"  {'wall clock':56} {s['wall_seconds']:8.1f}s")


def test_real_run_produces_a_report(run):
    assert run["report_markdown"]


def test_real_run_verdicts_are_known_values(run):
    assert run["check_results"]
    assert {r.verdict for r in run["check_results"]} <= {"pass", "fail", "not_applicable", "unverified"}


def test_real_run_score_is_computed_from_check_results(run):
    assert compute_score(run["check_results"]) == run["score"]


def test_real_run_has_at_least_one_section_review(run):
    assert any(o.review is not None for o in run["outcomes"])


def test_real_run_llm_passes_quote_the_paper(run):
    text = MINI_PAPER.read_text(encoding="utf-8")
    for r in run["check_results"]:
        if r.method == "llm" and r.verdict == "pass":
            assert quote_in_text(r.evidence_quote, text), f"{r.check_id}: {r.evidence_quote!r}"
