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
