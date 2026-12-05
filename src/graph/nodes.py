"""Top-level graph nodes. Each takes (state, deps) and returns a partial state update."""

from __future__ import annotations

import functools
import time
from pathlib import Path

from langgraph.types import Send

from src.graph.deps import GraphDeps
from src.graph.state import NodeTiming, ReviewState
from src.parsing.paper import parse_paper
from src.parsing.sections import fit_to_budget
from src.report import render_markdown, report_to_json
from src.scoring.deterministic import run_deterministic
from src.scoring.score import compute_score, merge_llm_verdicts

# acknowledgments stay reviewable (owner, 2026-11-29); the Responsible NLP Checklist holds the authors'
# answers, not the paper (owner, 2026-12-05). Appendices after References are reviewed.
NOT_REVIEWED = ("references", "author_checklist")


def timed(node: str):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(state, deps):
            t0 = time.perf_counter()
            out = fn(state, deps)
            out["timings"] = [NodeTiming(node=node, label=node, seconds=round(time.perf_counter() - t0, 3))]
            return out
        return wrapper
    return deco


@timed("parse")
def parse_node(state: ReviewState, deps: GraphDeps) -> dict:
    return {"paper": parse_paper(Path(state["file_path"]))}


@timed("split_sections")
def split_node(state: ReviewState, deps: GraphDeps) -> dict:
    sections = [s for s in state["paper"].sections if s.name not in NOT_REVIEWED and s.text.strip()]
    return {"section_parts": fit_to_budget(sections, deps.settings.section_token_budget)}


def route_sections(state: ReviewState) -> list[Send] | str:
    parts = state.get("section_parts") or []
    if not parts:
        return "compliance"
    return [Send("review_section", {"section": s, "venue": state["venue"]}) for s in parts]


def _short(reason: str, limit: int = 160) -> str:
    return reason if len(reason) <= limit else reason[: limit - 1] + "…"


@timed("compliance")
def compliance_node(state: ReviewState, deps: GraphDeps) -> dict:
    venue = state["venue"]
    checklist = deps.checklist_for(venue)
    outcomes = state.get("outcomes") or []
    results = []
    for item in checklist.items:
        if item.method == "deterministic":
            results.append(run_deterministic(item, state["paper"], venue))
            continue
        relevant = [o for o in outcomes if o.section.name in item.applies_to]
        pairs = [(o.section.label, v) for o in relevant for v in o.verdicts if v.check_id == item.id]
        failed = [f"{o.section.label} ({_short(o.invalid_checks[item.id])})"
                  for o in relevant if item.id in o.invalid_checks]
        results.append(merge_llm_verdicts(item, venue, pairs, failed))
    return {"check_results": results}


@timed("aggregate")
def aggregate_node(state: ReviewState, deps: GraphDeps) -> dict:
    return {"score": compute_score(state["check_results"])}


@timed("report")
def report_node(state: ReviewState, deps: GraphDeps) -> dict:
    venue = state["venue"]
    args = (state, deps.checklist_for(venue), deps.store_for(venue), deps.settings)
    return {"report_markdown": render_markdown(*args), "report_json": report_to_json(*args)}
