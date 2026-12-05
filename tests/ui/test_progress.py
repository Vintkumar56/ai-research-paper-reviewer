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
