"""Failure handling in the graph: request timeouts, dropped connections, retries and the fallback model."""

from dataclasses import replace

import httpx
import pytest

from src.graph.build import build_graph, run_review
from tests.fakes import FailingLLM, RuleBasedLLM
from tests.graph.test_build import PAPER_MD

METHOD = "2 Method"


@pytest.fixture
def paper_path(tmp_path) -> str:
    p = tmp_path / "paper.md"
    p.write_text(PAPER_MD, encoding="utf-8")
    return str(p)


@pytest.fixture
def fast_settings(settings):
    return replace(settings, llm_retry_wait_s=0.0)


def _deps(make_deps, settings, llm, fallback=None):
    return replace(make_deps([]), settings=settings, llm=llm, fallback_llm=fallback)


def _outcome(state, label):
    return next(o for o in state["outcomes"] if o.section.label == label)


def test_hung_call_is_retried_then_section_succeeds(make_deps, fast_settings, paper_path):
    llm = FailingLLM(RuleBasedLLM(), lambda: httpx.ReadTimeout("timed out"), fail_times=1)
    state = run_review(build_graph(_deps(make_deps, fast_settings, llm)), paper_path, "arr")
    assert llm.failed == 1
    assert all(o.review is not None and not o.errors for o in state["outcomes"])
    assert all(o.model == "llama3" for o in state["outcomes"])


def test_connection_drop_without_fallback_marks_section_failed_and_run_continues(
        make_deps, fast_settings, paper_path):
    llm = FailingLLM(RuleBasedLLM(), lambda: httpx.ConnectError("refused"), sections={METHOD})
    state = run_review(build_graph(_deps(make_deps, fast_settings, llm)), paper_path, "arr")

    assert state["report_markdown"].startswith("# Review report")
    assert llm.attempts.count(METHOD) == fast_settings.llm_attempts  # one call per attempt, then give up
    failed = _outcome(state, METHOD)
    assert failed.review is None and failed.compliance_failed
    assert any("connection" in e.lower() for e in failed.errors)
    assert set(failed.invalid_checks) == {"ARR-REPRO-01"}
    others = [o for o in state["outcomes"] if o.section.label != METHOD]
    assert others and all(o.review is not None and not o.errors for o in others)
    assert METHOD in state["report_markdown"] and "connection" in state["report_markdown"].lower()


def test_fallback_model_reviews_section_after_primary_times_out(make_deps, fast_settings, paper_path):
    settings = replace(fast_settings, fallback_model="qwen2.5:7b")
    primary = FailingLLM(RuleBasedLLM(), lambda: httpx.ReadTimeout("timed out"))  # always times out
    fallback = RuleBasedLLM()
    state = run_review(build_graph(_deps(make_deps, settings, primary, fallback)), paper_path, "arr")

    n_sections = len(state["outcomes"])
    assert len(primary.attempts) == settings.llm_attempts * n_sections
    assert all(o.review is not None and not o.errors for o in state["outcomes"])
    assert all(o.model == "qwen2.5:7b" for o in state["outcomes"])
    assert "qwen2.5:7b" in state["report_markdown"]
    assert state["report_json"]["sections"][0]["model"] == "qwen2.5:7b"


def test_fallback_that_also_fails_marks_section_failed(make_deps, fast_settings, paper_path):
    settings = replace(fast_settings, fallback_model="qwen2.5:7b")
    timeout = lambda: httpx.ReadTimeout("timed out")  # noqa: E731
    primary = FailingLLM(RuleBasedLLM(), timeout, sections={METHOD})
    fallback = FailingLLM(RuleBasedLLM(), timeout, sections={METHOD})
    state = run_review(build_graph(_deps(make_deps, settings, primary, fallback)), paper_path, "arr")

    assert primary.attempts.count(METHOD) == settings.llm_attempts
    assert fallback.attempts.count(METHOD) == 1
    failed = _outcome(state, METHOD)
    assert failed.review is None and any("timed out" in e for e in failed.errors)


def test_invalid_output_is_not_retried_at_node_level(make_deps, fast_settings, paper_path):
    from src.llm.client import LLMOutputError

    llm = FailingLLM(RuleBasedLLM(), lambda: LLMOutputError("SectionReview", "bad", ""), sections={METHOD})
    state = run_review(build_graph(_deps(make_deps, fast_settings, llm)), paper_path, "arr")
    assert llm.attempts.count(METHOD) == 2  # one review call + one compliance call, no node retry
    assert _outcome(state, METHOD).review is None
