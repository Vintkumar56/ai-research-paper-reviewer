"""The `judge` node: reads the combined section outputs and adds flags. Deterministic (no LLM call),
and it never changes check results or the score (owner, 2026-12-05)."""

from __future__ import annotations

import re
from itertools import combinations

from src.graph.deps import GraphDeps
from src.graph.nodes import timed
from src.graph.state import JudgeFlag, ReviewState, SectionOutcome

DUPLICATE_JACCARD = 0.6  # share of content words two weaknesses must have in common
_STOPWORDS = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was "
                       "were with".split())


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"\w+", text.lower()) if w not in _STOPWORDS)


def _norm_quote(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def contradictions(outcomes: list[SectionOutcome]) -> list[JudgeFlag]:
    by_check: dict[str, dict[str, list[str]]] = {}
    for o in outcomes:
        for v in o.verdicts:
            if v.verdict in ("pass", "fail"):
                by_check.setdefault(v.check_id, {"pass": [], "fail": []})[v.verdict].append(o.section.label)
    flags = []
    for check_id, seen in by_check.items():
        if seen["pass"] and seen["fail"]:
            flags.append(JudgeFlag(
                kind="contradiction", check_id=check_id, sections=seen["pass"] + seen["fail"],
                message=(f"{check_id}: pass in {', '.join(seen['pass'])} but fail in {', '.join(seen['fail'])}. "
                         "The merged verdict is pass (any validated pass wins); check the failing section.")))
    return flags


def _is_duplicate(a, b) -> bool:
    if a.paper_quote and b.paper_quote and _norm_quote(a.paper_quote) == _norm_quote(b.paper_quote):
        return True
    wa, wb = _words(a.text), _words(b.text)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= DUPLICATE_JACCARD


def duplicate_weaknesses(outcomes: list[SectionOutcome]) -> list[JudgeFlag]:
    items = [(o.section.label, c) for o in outcomes if o.review
             for c in o.review.comments if c.kind == "weakness"]
    flags = []
    for (la, a), (lb, b) in combinations(items, 2):
        if la != lb and _is_duplicate(a, b):
            flags.append(JudgeFlag(kind="duplicate_weakness", sections=[la, lb],
                                   message=f'The same weakness is raised in {la} and {lb}: "{a.text}"'))
    return flags


def failed_sections(outcomes: list[SectionOutcome], main_model: str) -> list[JudgeFlag]:
    flags = []
    for o in outcomes:
        if o.errors:
            flags.append(JudgeFlag(kind="failed_section", sections=[o.section.label],
                                   message=f"{o.section.label}: {o.errors[0]}"))
        if o.model and o.model != main_model:
            flags.append(JudgeFlag(kind="fallback_model", sections=[o.section.label],
                                   message=f"{o.section.label} was reviewed by the fallback model {o.model}."))
    return flags


@timed("judge")
def judge_node(state: ReviewState, deps: GraphDeps) -> dict:
    outcomes = state.get("outcomes") or []
    flags = contradictions(outcomes) + duplicate_weaknesses(outcomes) + failed_sections(outcomes, deps.settings.model)
    return {"judge_flags": flags}
