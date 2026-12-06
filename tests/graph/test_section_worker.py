import pytest

from src.graph.section_worker import (
    checks_for_section,
    judge_section_checks,
    retrieve_guidelines,
    review_section_node,
)
from src.llm.client import OllamaUnavailableError
from src.llm.schemas import CheckVerdict, ComplianceVerdicts, ReviewComment, SectionReview
from src.parsing.sections import Section
from src.graph.nodes import plan_task
from src.rag.checklist import load_checklist
from tests.conftest import EXPERIMENTS_TEXT, FIXTURE_DIR, METHODS_TEXT

CHECKLIST = load_checklist("test", FIXTURE_DIR)


def task(section, check_ids=None):
    t = plan_task(section, "arr", CHECKLIST)
    return t if check_ids is None else {**t, "check_ids": check_ids}


METHODS = Section(name="methods", title="2 Method", text=METHODS_TEXT)
EXPERIMENTS = Section(name="experiments", title="3 Experiments", text=EXPERIMENTS_TEXT)
REVIEW = SectionReview(comments=[ReviewComment(kind="strength", text="The tuning split is stated.",
                                               paper_quote="selected on the development set")])
VERDICTS = ComplianceVerdicts(verdicts=[CheckVerdict(
    check_id="ARR-REPRO-01", verdict="pass", paper_quote="learning rate of 3e-5",
    guideline_chunk_id="arr:ARR-REPRO-01", rationale="Learning rate and tuning are given.")])


def test_checks_for_section_filters_llm_and_scope(fixture_checklist):
    assert [c.id for c in checks_for_section(fixture_checklist, METHODS)] == ["ARR-REPRO-01"]
    assert [c.id for c in checks_for_section(fixture_checklist, EXPERIMENTS)] == ["ARR-REPRO-01", "ARR-REPRO-02"]
    assert checks_for_section(fixture_checklist, Section(name="abstract", title="A", text="x")) == []


def test_retrieve_returns_k_sorted(hash_store):
    hits = retrieve_guidelines(METHODS, hash_store, k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_judge_skips_llm_when_no_checks(make_deps):
    deps = make_deps([])
    assert judge_section_checks(METHODS, [], [], "arr", deps) is None
    assert deps.llm.calls == []


def test_judge_lets_model_cite_each_checks_own_rule(make_deps, fixture_checklist):
    deps = make_deps([VERDICTS])
    checks = checks_for_section(fixture_checklist, METHODS)
    out = judge_section_checks(METHODS, checks, [], "arr", deps)
    assert out.verdicts[0].guideline_chunk_id == "arr:ARR-REPRO-01"
    assert "[arr:ARR-REPRO-01]" in deps.llm.calls[0][-1].content


def test_review_section_node_happy_path(make_deps):
    deps = make_deps([REVIEW, VERDICTS])
    out = review_section_node(task(METHODS), deps)
    (outcome,) = out["outcomes"]
    assert outcome.errors == [] and not outcome.compliance_failed
    assert outcome.review == REVIEW
    assert [v.check_id for v in outcome.verdicts] == ["ARR-REPRO-01"]
    assert outcome.passages
    assert out["timings"][0].node == "review_section"
    assert out["timings"][0].label == "2 Method"


def test_review_section_node_records_error_and_continues(make_deps):
    deps = make_deps([REVIEW, ("bad", "{"), ("bad", "{")])
    (outcome,) = review_section_node(task(METHODS), deps)["outcomes"]
    assert len(outcome.errors) == 1 and "ComplianceVerdicts" in outcome.errors[0]
    assert outcome.compliance_failed
    assert outcome.review == REVIEW
    assert outcome.verdicts == []


def test_review_failure_does_not_mark_compliance_failed(make_deps):
    deps = make_deps([("bad", "{"), ("bad", "{"), VERDICTS])
    (outcome,) = review_section_node(task(METHODS), deps)["outcomes"]
    assert outcome.review is None and "SectionReview" in outcome.errors[0]
    assert not outcome.compliance_failed and outcome.verdicts


def test_ollama_down_propagates(make_deps):
    import httpx

    deps = make_deps([httpx.ConnectError("refused")])
    with pytest.raises(OllamaUnavailableError):
        review_section_node(task(METHODS), deps)


def test_worker_returns_normalized_chunk_ids(make_deps):
    unprefixed = ComplianceVerdicts(verdicts=[VERDICTS.verdicts[0].model_copy(update={"guideline_chunk_id": "ARR-REPRO-01"})])
    deps = make_deps([REVIEW, unprefixed])
    (outcome,) = review_section_node(task(METHODS), deps)["outcomes"]
    assert outcome.errors == []
    assert outcome.verdicts[0].guideline_chunk_id == "arr:ARR-REPRO-01"
    assert len(deps.llm.calls) == 2  # accepted first time, no retry


NO_COMMENTS = SectionReview(comments=[])


def _verdict(check_id, verdict, quote, chunk=None):
    return CheckVerdict(check_id=check_id, verdict=verdict, paper_quote=quote,
                        guideline_chunk_id=chunk or f"arr:{check_id}", rationale="Reason given here.")


def test_one_invalid_verdict_is_unverified_only_for_that_check(make_deps):
    mixed = ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "pass", "we used ten seeds"),
                                         _verdict("ARR-REPRO-02", "fail", "")])
    deps = make_deps([NO_COMMENTS, mixed])
    (outcome,) = review_section_node(task(EXPERIMENTS), deps)["outcomes"]
    assert len(deps.llm.calls) == 2  # no retry: one verdict was valid
    assert [v.check_id for v in outcome.verdicts] == ["ARR-REPRO-02"]
    assert list(outcome.invalid_checks) == ["ARR-REPRO-01"]
    assert "paper_quote" in outcome.invalid_checks["ARR-REPRO-01"]
    assert outcome.errors == [] and not outcome.compliance_failed


def test_retries_once_when_every_verdict_invalid(make_deps):
    bad = ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "pass", ""), _verdict("ARR-REPRO-02", "pass", "")])
    good = ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "fail", ""), _verdict("ARR-REPRO-02", "fail", "")])
    deps = make_deps([NO_COMMENTS, bad, good])
    (outcome,) = review_section_node(task(EXPERIMENTS), deps)["outcomes"]
    assert len(deps.llm.calls) == 3
    assert len(outcome.verdicts) == 2 and outcome.invalid_checks == {}


def test_whole_output_failure_marks_each_check_invalid(make_deps):
    deps = make_deps([NO_COMMENTS, ("bad", "{"), ("bad", "{")])
    (outcome,) = review_section_node(task(EXPERIMENTS), deps)["outcomes"]
    assert set(outcome.invalid_checks) == {"ARR-REPRO-01", "ARR-REPRO-02"}
    assert outcome.compliance_failed and outcome.verdicts == []


def test_batches_split_at_most_n():
    from src.graph.section_worker import batches

    assert [len(b) for b in batches(list(range(9)), 4)] == [4, 4, 1]
    assert [len(b) for b in batches(list(range(4)), 4)] == [4]
    assert batches([], 4) == []


def _one_per_batch(make_deps, responses):
    from dataclasses import replace

    deps = make_deps(responses)
    return replace(deps, settings=replace(deps.settings, max_checks_per_call=1))


def test_checks_are_judged_in_batches(make_deps, fixture_checklist):
    deps = _one_per_batch(make_deps, [ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "fail", "")]),
                                      ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-02", "fail", "")])])
    checks = checks_for_section(fixture_checklist, EXPERIMENTS)
    out = judge_section_checks(EXPERIMENTS, checks, [], "arr", deps)
    assert len(deps.llm.calls) == 2
    first, second = (c[-1].content for c in deps.llm.calls)
    assert "- ARR-REPRO-01 (" in first and "- ARR-REPRO-02 (" not in first
    assert "- ARR-REPRO-02 (" in second and "- ARR-REPRO-01 (" not in second
    assert [v.check_id for v in out.verdicts] == ["ARR-REPRO-01", "ARR-REPRO-02"] and out.invalid == {}


def test_failed_batch_marks_only_its_own_checks(make_deps, fixture_checklist):
    deps = _one_per_batch(make_deps, [("bad", "{"), ("bad", "{"),
                                      ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-02", "fail", "")])])
    out = judge_section_checks(EXPERIMENTS, checks_for_section(fixture_checklist, EXPERIMENTS), [], "arr", deps)
    assert list(out.invalid) == ["ARR-REPRO-01"] and len(out.errors) == 1
    assert [v.check_id for v in out.verdicts] == ["ARR-REPRO-02"]


def test_section_timing_counts_llm_calls_including_retries(make_deps):
    deps = make_deps([REVIEW, ("bad", "{"), ("bad", "{")])
    (timing,) = review_section_node(task(METHODS), deps)["timings"]
    assert timing.llm_calls == 3


def test_section_time_excludes_lock_wait(make_deps):
    import threading
    import time

    deps = make_deps([REVIEW, VERDICTS])
    deps.llm_lock.acquire()
    threading.Timer(0.3, deps.llm_lock.release).start()
    t0 = time.perf_counter()
    (timing,) = review_section_node(task(METHODS), deps)["timings"]
    wall = time.perf_counter() - t0
    assert timing.lock_wait >= 0.25
    assert timing.seconds < 0.25
    assert timing.seconds + timing.lock_wait <= wall + 0.01


def test_retry_message_names_each_check_that_passed_without_quote(make_deps):
    bad = ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "pass", ""), _verdict("ARR-REPRO-02", "pass", "")])
    good = ComplianceVerdicts(verdicts=[_verdict("ARR-REPRO-01", "fail", ""), _verdict("ARR-REPRO-02", "fail", "")])
    deps = make_deps([NO_COMMENTS, bad, good])
    review_section_node(task(EXPERIMENTS), deps)
    retry_note = deps.llm.calls[2][-1].content
    assert "previous output was invalid" in retry_note
    for cid in ("ARR-REPRO-01", "ARR-REPRO-02"):
        assert f"verdict {cid}: a pass verdict needs a paper_quote" in retry_note


def test_review_section_node_keeps_rejected_comments_out_and_records_them(make_deps):
    mixed = SectionReview(comments=[
        ReviewComment(kind="strength", text="The tuning split is stated.", paper_quote="selected on the development set"),
        ReviewComment(kind="weakness", text="The section could benefit from more visual aids."),
    ])
    deps = make_deps([mixed, VERDICTS])
    (outcome,) = review_section_node(task(METHODS), deps)["outcomes"]
    assert [c.kind for c in outcome.review.comments] == ["strength"]
    assert [(r.kind, r.reason) for r in outcome.rejected_comments] == [("weakness", "no_quote")]
    assert len(deps.llm.calls) == 2  # no retry: one comment was usable


def test_arr_appendix_is_checked_for_repro_and_annotator_checks_only():
    from pathlib import Path

    from src.rag.checklist import load_checklist

    arr = load_checklist("arr", Path("data/guidelines/checklists"))
    appendix = Section(name="appendix", title="Appendices", text="x")
    assert sorted(c.id for c in checks_for_section(arr, appendix)) == [
        "ARR-ETHICS-03", "ARR-REPRO-01", "ARR-REPRO-02", "ARR-REPRO-03",
        "ARR-REPRO-04", "ARR-REPRO-05", "ARR-REPRO-06"]


def test_worker_judges_exactly_the_planned_checks(make_deps):
    from dataclasses import replace

    from tests.fakes import RuleBasedLLM

    deps = replace(make_deps([]), llm=RuleBasedLLM())
    (outcome,) = review_section_node(task(EXPERIMENTS, ["ARR-REPRO-02"]), deps)["outcomes"]
    assert [v.check_id for v in outcome.verdicts] == ["ARR-REPRO-02"]


def test_retrieval_runs_outside_the_llm_lock(make_deps, hash_store):
    import threading
    from dataclasses import replace

    retrieved = threading.Event()

    class SpyStore:
        def __getattr__(self, name):
            return getattr(hash_store, name)

        def search(self, query, k):
            retrieved.set()
            return hash_store.search(query, k)

    deps = replace(make_deps([REVIEW, VERDICTS]), store_for=lambda venue: SpyStore())
    deps.llm_lock.acquire()  # another section is using the LLM
    worker = threading.Thread(target=review_section_node, args=(task(METHODS), deps))
    worker.start()
    try:
        assert retrieved.wait(2.0), "retrieval waited for the LLM lock"
    finally:
        deps.llm_lock.release()
        worker.join(5)


def test_retrieval_time_is_reported_apart_from_lock_held_time(make_deps, hash_store):
    import time
    from dataclasses import replace

    class SlowStore:
        def __getattr__(self, name):
            return getattr(hash_store, name)

        def search(self, query, k):
            time.sleep(0.2)  # test double only
            return hash_store.search(query, k)

    deps = replace(make_deps([REVIEW, VERDICTS]), store_for=lambda venue: SlowStore())
    (timing,) = review_section_node(task(METHODS), deps)["timings"]
    assert timing.retrieval_s >= 0.2
    assert timing.seconds < 0.2  # lock-held time only, so steps never double-count wall clock


def test_worker_rejects_suggesting_a_section_the_paper_has(make_deps):
    review = SectionReview(comments=[
        REVIEW.comments[0],
        ReviewComment(kind="suggestion", text="Consider adding a brief abstract.",
                      paper_quote="selected on the development set")])
    t = {**task(METHODS), "paper_sections": ["abstract", "methods", "experiments"]}
    out = review_section_node(t, make_deps([review, VERDICTS]))["outcomes"][0]
    assert [c.text for c in out.review.comments] == ["The tuning split is stated."]
    assert [(r.text, r.reason) for r in out.rejected_comments] == [("Consider adding a brief abstract.", "generic")]
