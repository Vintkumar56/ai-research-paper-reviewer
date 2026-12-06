"""Map LangGraph v2 stream chunks (see src.graph.build.stream_review) to UI progress events.

Pure functions: the caller passes the clock readings, so nothing here sleeps or reads time.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ProgressEvent(BaseModel):
    node: str
    label: str
    status: Literal["done", "info"]
    elapsed_s: float


def _node_label(node: str, update) -> str:
    if node == "review_section" and update and update.get("outcomes"):
        return update["outcomes"][0].section.label
    return node


def to_progress_events(chunk: dict, started_at: float, now: float) -> list[ProgressEvent]:
    """One 'done' event per node in an 'updates' chunk, one 'info' event per 'custom' chunk."""
    elapsed = now - started_at
    if chunk["type"] == "updates":
        return [ProgressEvent(node=node, label=_node_label(node, update), status="done", elapsed_s=elapsed)
                for node, update in chunk["data"].items()]
    if chunk["type"] == "custom":
        d = chunk["data"]
        return [ProgressEvent(node=d.get("node", ""), label=f"{d.get('section', '')}: {d.get('status', '')}",
                              status="info", elapsed_s=elapsed)]
    return []


_DONE_TEXT = {
    "parse": "Parsed the paper",
    "compliance": "Merged the checklist verdicts",
    "judge": "Judge checked for contradictions",
    "aggregate": "Computed the score",
    "report": "Wrote the report",
}


class ProgressLog:
    """The growing list of completed steps shown inside st.status: each planned task, each finished
    section and each other graph step, plus the latest in-progress status line."""

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.current: str = ""
        self._plan_time: list[int] = []  # indexes of planned lines waiting for the plan node's time

    def add(self, ev: ProgressEvent) -> None:
        stamp = f"`{ev.elapsed_s:6.1f}s`"
        if ev.status == "info" and ev.node == "plan":
            section, _, checks = ev.label.partition(": planned: ")
            self._plan_time.append(len(self.steps))
            self.steps.append(f"Planned **{section}**: {checks}")
        elif ev.status == "info":
            self.current = ev.label
        elif ev.node == "plan":
            # Planned lines are streamed before the plan node finishes; stamp them with its time.
            for i in self._plan_time:
                self.steps[i] = f"{stamp} {self.steps[i]}"
            self._plan_time = []
        elif ev.node == "review_section":
            self.steps.append(f"{stamp} Reviewed **{ev.label}**")
        else:
            self.steps.append(f"{stamp} {_DONE_TEXT.get(ev.node, ev.label + ' done')}")

    def markdown(self) -> str:
        return "\n".join(f"- {s}" for s in self.steps)
