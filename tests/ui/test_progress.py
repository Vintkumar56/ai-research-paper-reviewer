"""Task C1: LangGraph v2 stream chunks -> ProgressEvent (no Streamlit needed)."""

import pytest

from src.graph.state import SectionOutcome
from src.parsing.sections import Section
from src.ui.progress import ProgressEvent, to_progress_events


def _outcome(title: str, part: int = 1, total: int = 1) -> SectionOutcome:
    sec = Section(name="methods", title=title, text="x", part=part, total_parts=total)
    return SectionOutcome(section=sec, passages=[], review=None, verdicts=[], errors=[])


def test_updates_chunk_to_done_event():
    chunk = {"type": "updates", "ns": (), "data": {"parse": {"paper": object()}}}
    assert to_progress_events(chunk, started_at=10.0, now=12.5) == [
        ProgressEvent(node="parse", label="parse", status="done", elapsed_s=2.5)
    ]


def test_updates_chunk_with_several_nodes_gives_one_event_each():
    chunk = {"type": "updates", "ns": (), "data": {"compliance": None, "aggregate": {}}}
    events = to_progress_events(chunk, started_at=0.0, now=1.0)
    assert [(e.node, e.label, e.status) for e in events] == [
        ("compliance", "compliance", "done"), ("aggregate", "aggregate", "done")]


def test_review_section_label_uses_section():
    chunk = {"type": "updates", "ns": (),
             "data": {"review_section": {"outcomes": [_outcome("2 Method", part=2, total=3)]}}}
    [event] = to_progress_events(chunk, started_at=0.0, now=4.0)
    assert event.node == "review_section"
    assert event.label == "2 Method (part 2/3)"
    assert event.status == "done"


def test_custom_chunk_to_info_event():
    chunk = {"type": "custom", "ns": (),
             "data": {"node": "review_section", "section": "Abstract", "status": "retrieving guidelines"}}
    assert to_progress_events(chunk, started_at=1.0, now=3.0) == [
        ProgressEvent(node="review_section", label="Abstract: retrieving guidelines", status="info", elapsed_s=2.0)
    ]


def test_elapsed_computed():
    chunk = {"type": "updates", "ns": (), "data": {"report": {}}}
    [event] = to_progress_events(chunk, started_at=100.25, now=163.75)
    assert event.elapsed_s == pytest.approx(63.5)


def test_values_chunk_gives_no_events():
    assert to_progress_events({"type": "values", "ns": (), "data": {}}, started_at=0.0, now=1.0) == []


# --- the growing list of completed steps shown inside st.status (C5 fix 5) ----------------------

def _info(node, label, t=1.0):
    return ProgressEvent(node=node, label=label, status="info", elapsed_s=t)


def _done(node, label, t=1.0):
    return ProgressEvent(node=node, label=label, status="done", elapsed_s=t)


def test_log_keeps_every_completed_step_in_order():
    from src.ui.progress import ProgressLog

    log = ProgressLog()
    for ev in [_done("parse", "parse", 1.2),
               _info("plan", "Abstract: planned: review only"),
               _info("plan", "2 Methods: planned: ARR-REPRO-01, ARR-REPRO-02"),
               _done("plan", "plan", 1.3),
               _info("review_section", "Abstract: retrieving"),
               _info("review_section", "Abstract: reviewing"),
               _done("review_section", "Abstract", 40.5),
               _done("review_section", "2 Methods", 95.0)]:
        log.add(ev)
    assert log.steps == [
        "`   1.2s` Parsed the paper",
        "`   1.3s` Planned **Abstract**: review only",
        "`   1.3s` Planned **2 Methods**: ARR-REPRO-01, ARR-REPRO-02",
        "`  40.5s` Reviewed **Abstract**",
        "`  95.0s` Reviewed **2 Methods**",
    ]
    assert log.current == "Abstract: reviewing"


def test_log_markdown_is_a_list_that_grows():
    from src.ui.progress import ProgressLog

    log = ProgressLog()
    log.add(_done("parse", "parse", 1.0))
    one = log.markdown()
    log.add(_done("review_section", "Abstract", 9.0))
    two = log.markdown()
    assert one.count("\n- ") + one.startswith("- ") == 1
    assert two.startswith(one) and two.count("- ") == 2


def test_log_names_the_final_steps():
    from src.ui.progress import ProgressLog

    log = ProgressLog()
    for node in ("compliance", "judge", "aggregate", "report"):
        log.add(_done(node, node, 2.0))
    assert [s.split("s` ", 1)[1] for s in log.steps] == [
        "Merged the checklist verdicts", "Judge checked for contradictions", "Computed the score",
        "Wrote the report"]
