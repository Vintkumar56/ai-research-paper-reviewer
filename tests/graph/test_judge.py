"""Deterministic judge: reads the combined output, adds flags, never changes the score."""

from dataclasses import replace

from src.graph.judge import judge_node
from src.graph.state import SectionOutcome
from src.llm.schemas import CheckVerdict, ReviewComment, SectionReview
from src.parsing.sections import Section


def _verdict(check_id, v, quote="q"):
    return CheckVerdict(check_id=check_id, verdict=v, paper_quote=quote if v == "pass" else "",
                        guideline_chunk_id=f"arr:{check_id}", rationale="reason")


def _outcome(title, name="methods", verdicts=(), weaknesses=(), errors=(), model="llama3", part=1, total=1):
    review = SectionReview(comments=[ReviewComment(kind="weakness", text=t, paper_quote=q) for t, q in weaknesses])
    return SectionOutcome(section=Section(name=name, title=title, text="t", part=part, total_parts=total),
                          passages=[], review=review, verdicts=list(verdicts), errors=list(errors), model=model)


def _flags(outcomes, make_deps, **kw):
    return judge_node({"outcomes": outcomes, "venue": "arr", **kw}, make_deps([]))["judge_flags"]


def test_flags_check_that_passes_in_one_section_and_fails_in_another(make_deps):
    flags = _flags([_outcome("2 Method", verdicts=[_verdict("ARR-REPRO-01", "pass")]),
                    _outcome("3 Experiments", "experiments", verdicts=[_verdict("ARR-REPRO-01", "fail")])], make_deps)
    (f,) = flags
    assert f.kind == "contradiction" and f.check_id == "ARR-REPRO-01"
    assert f.sections == ["2 Method", "3 Experiments"]
    assert "pass in 2 Method" in f.message and "fail in 3 Experiments" in f.message


def test_no_flag_when_sections_agree(make_deps):
    flags = _flags([_outcome("2 Method", verdicts=[_verdict("ARR-REPRO-01", "fail")]),
                    _outcome("3 Experiments", "experiments", verdicts=[_verdict("ARR-REPRO-01", "fail")])], make_deps)
    assert flags == []


def test_flags_duplicate_weaknesses_across_sections(make_deps):
    flags = _flags([
        _outcome("2 Method", weaknesses=[("The random seeds used are never reported.", "five runs")]),
        _outcome("3 Experiments", "experiments",
                 weaknesses=[("Random seeds used are never reported", "averaged over runs")]),
    ], make_deps)
    (f,) = flags
    assert f.kind == "duplicate_weakness" and f.sections == ["2 Method", "3 Experiments"]


def test_same_quote_counts_as_duplicate_even_when_wording_differs(make_deps):
    flags = _flags([
        _outcome("2 Method", weaknesses=[("No tuning budget is given.", "selected on the development set")]),
        _outcome("4 Analysis", "analysis", weaknesses=[("Model selection is unclear.", "Selected on the development set.")]),
    ], make_deps)
    assert [f.kind for f in flags] == ["duplicate_weakness"]


def test_different_weaknesses_are_not_flagged(make_deps):
    flags = _flags([
        _outcome("2 Method", weaknesses=[("The random seeds are never reported.", "five runs")]),
        _outcome("3 Experiments", "experiments", weaknesses=[("Table 2 has no standard deviations.", "Table 2")]),
    ], make_deps)
    assert flags == []


def test_flags_failed_section_and_fallback_model(make_deps):
    flags = _flags([
        _outcome("2 Method", errors=["review: gave up after 2 attempt(s), the last with llama3: request timed out"]),
        _outcome("3 Experiments", "experiments", model="qwen2.5:7b"),
    ], make_deps)
    kinds = {f.kind: f for f in flags}
    assert kinds["failed_section"].sections == ["2 Method"] and "timed out" in kinds["failed_section"].message
    assert kinds["fallback_model"].sections == ["3 Experiments"] and "qwen2.5:7b" in kinds["fallback_model"].message


def test_judge_returns_only_flags_and_timing(make_deps):
    out = judge_node({"outcomes": [], "venue": "arr", "check_results": [], "score": None}, make_deps([]))
    assert set(out) == {"judge_flags", "timings"}


def test_score_is_identical_with_and_without_flags(make_deps, tmp_path):
    from src.graph.build import NODE_NAMES, build_graph, run_review
    from src.scoring.score import compute_score
    from tests.fakes import FailingLLM, RuleBasedLLM
    from tests.graph.test_build import PAPER_MD
    import httpx

    path = tmp_path / "paper.md"
    path.write_text(PAPER_MD, encoding="utf-8")
    deps = make_deps([])
    deps = replace(deps, settings=replace(deps.settings, llm_retry_wait_s=0.0),
                   llm=FailingLLM(RuleBasedLLM(), lambda: httpx.ConnectError("refused"), sections={"2 Method"}))
    state = run_review(build_graph(deps), str(path), "arr")
    assert "judge" in NODE_NAMES
    assert any(f.kind == "failed_section" for f in state["judge_flags"])
    assert state["score"] == compute_score(state["check_results"])
    assert "## Judge flags" in state["report_markdown"]
    assert state["report_json"]["judge_flags"][0]["kind"] in {"failed_section", "contradiction",
                                                               "duplicate_weakness", "fallback_model"}
