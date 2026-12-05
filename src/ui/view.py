"""Pure helpers that turn a report_json (src.report.report_to_json) into what the Streamlit app shows.

No Streamlit here, so everything is unit-tested without a browser.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from src.rag.store import IndexMissingError, StaleIndexError

CATEGORY_LABELS = {
    "structure": "Structure",
    "formatting": "Formatting",
    "ethics_reproducibility": "Ethics & reproducibility",
}

VERDICT_LABELS = {"not_applicable": "n/a"}

# Soft fills that keep dark text readable; one per verdict.
VERDICT_STYLES = {
    "pass": "background-color: #e3f1e6; color: #1e5631",
    "fail": "background-color: #f9e0e0; color: #8a1c1c",
    "n/a": "background-color: #eceff3; color: #4a5361",
    "unverified": "background-color: #fdf1d8; color: #7a5300",
}


@dataclass(frozen=True)
class ScoreCard:
    label: str
    value: str
    detail: str


@dataclass(frozen=True)
class IndexStatus:
    venue: str
    state: str  # ready | missing | stale
    message: str


def category_label(name: str) -> str:
    return CATEGORY_LABELS.get(name, name.replace("_", " ").capitalize())


def _card(label: str, cs: dict) -> ScoreCard:
    n = cs["passed"] + cs["failed"]
    if cs["score"] is None:
        return ScoreCard(label, "—", "0 checks scored")
    return ScoreCard(label, f"{cs['score']:.1f}", f"{n} checks: {cs['passed']} passed, {cs['failed']} failed")


def score_cards(score: dict) -> list[ScoreCard]:
    """Overall first, then one card per category, each with its scored check count."""
    cards = [_card("Overall", score["overall"])]
    cards += [_card(category_label(cat), cs) for cat, cs in score["by_category"].items()]
    return cards


def verdict_label(verdict: str) -> str:
    return VERDICT_LABELS.get(verdict, verdict)


def verdict_style(verdict: str) -> str:
    return VERDICT_STYLES.get(verdict, "")


def checks_rows(checks: list[dict]) -> list[dict]:
    return [
        {
            "Check": c["check_id"],
            "Verdict": verdict_label(c["verdict"]),
            "Rationale": c.get("rationale") or "",
            "Evidence quote": c.get("evidence_quote") or "",
            "Evidence section": c.get("evidence_section") or "",
            "Guideline": c.get("citation") or "",
            "Method": c.get("method") or "",
        }
        for c in checks
    ]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def section_title(section: dict) -> str:
    parts = [section["label"], _plural(len(section["comments"]), "comment")]
    if section.get("rejected_comments"):
        parts.append(f"{len(section['rejected_comments'])} rejected")
    if section.get("errors"):
        parts.append(_plural(len(section["errors"]), "LLM error"))
    return " · ".join(parts)


def index_statuses(store_for: Callable[[str], object], venues: Iterable[str]) -> list[IndexStatus]:
    out = []
    for venue in venues:
        try:
            store = store_for(venue)
            out.append(IndexStatus(venue.upper(), "ready", f"{store.manifest.get('count', '?')} guideline chunks"))
        except IndexMissingError as e:
            out.append(IndexStatus(venue.upper(), "missing", str(e)))
        except StaleIndexError as e:
            out.append(IndexStatus(venue.upper(), "stale", str(e)))
    return out
