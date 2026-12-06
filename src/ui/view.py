"""Pure helpers that turn a report_json (src.report.report_to_json) into what the Streamlit app shows.

No Streamlit here, so everything is unit-tested without a browser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

from src.rag.store import IndexMissingError, StaleIndexError

CATEGORY_LABELS = {
    "structure": "Structure",
    "formatting": "Formatting",
    "ethics_reproducibility": "Ethics & reproducibility",
}

VERDICT_LABELS = {"not_applicable": "n/a"}

# Streamlit Markdown badges: a colour, an icon and the verdict word, so colour is never the only cue.
VERDICT_BADGES = {
    "pass": ("green", "check"),
    "fail": ("red", "close"),
    "unverified": ("orange", "help"),
    "not_applicable": ("gray", "remove"),
}

NB_HYPHEN = "‑"  # non-breaking hyphen: keeps check ids such as IEEE-PRES-01 on one line

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#$~|])")


@dataclass(frozen=True)
class ScoreCard:
    label: str
    value: str
    detail: str
    progress: float = 0.0  # score / 100 for the card's bar; 0 when nothing was scored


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
        return ScoreCard(label, "—", "none scored")
    return ScoreCard(label, f"{cs['score']:.1f}", f"{cs['passed']}/{n} passed",  # short: metric deltas don't wrap
                     progress=round(cs["score"] / 100, 4))


def score_cards(score: dict) -> list[ScoreCard]:
    """Overall first, then one card per category, each with its scored check count."""
    cards = [_card("Overall", score["overall"])]
    cards += [_card(category_label(cat), cs) for cat, cs in score["by_category"].items()]
    return cards


def verdict_label(verdict: str) -> str:
    return VERDICT_LABELS.get(verdict, verdict)


def md_escape(text: str) -> str:
    """Model text shown as Markdown: escape characters that would format it ($ starts LaTeX)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def verdict_badge(verdict: str) -> str:
    color, icon = VERDICT_BADGES.get(verdict, ("gray", "remove"))
    return f":{color}-badge[:material/{icon}: {verdict_label(verdict)}]"


def guideline_text(item: dict) -> str:
    """The short guideline label when the report has one, else the full citation (older reports)."""
    return item.get("guideline_label") or item.get("citation") or ""


def _evidence(c: dict) -> str:
    quote = c.get("evidence_quote") or ""
    if not quote:
        return ""
    section = c.get("evidence_section")
    return f"“{md_escape(quote)}”" + (f" ({md_escape(section)})" if section else "")


def checks_rows(checks: list[dict]) -> list[dict]:
    """Rows for st.table, which renders Markdown and wraps long text."""
    return [
        {
            "Check": f"`{c['check_id'].replace('-', NB_HYPHEN)}`",  # st.table can't set nowrap per column
            "Verdict": verdict_badge(c["verdict"]),
            "Rationale": md_escape(c.get("rationale") or ""),
            "Evidence": _evidence(c),
            "Guideline": md_escape(guideline_text(c)),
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


# --- design helpers (C5) ------------------------------------------------------------------------

_COUNT_COLUMNS = {"pass": "Passed", "fail": "Failed", "unverified": "Unverified", "not_applicable": "N/a"}


def verdict_counts(checks: list[dict]) -> list[dict]:
    """Checks per category and verdict, in first-seen category order (for the overview bar chart)."""
    rows: dict[str, dict] = {}
    for c in checks:
        label = category_label(c["category"])
        row = rows.setdefault(label, {"Category": label, **{col: 0 for col in _COUNT_COLUMNS.values()}})
        col = _COUNT_COLUMNS.get(c["verdict"])
        if col:
            row[col] += 1
    return list(rows.values())


KIND_BADGES = {
    "strength": ("green", "thumb_up", "Strength"),
    "weakness": ("red", "flag", "Weakness"),
    "suggestion": ("blue", "lightbulb", "Suggestion"),
}


def kind_badge(kind: str) -> str:
    color, icon, text = KIND_BADGES.get(kind, ("gray", "chat", kind.capitalize()))
    return f":{color}-badge[:material/{icon}: {text}]"


@dataclass(frozen=True)
class StatusBadge:
    label: str
    color: str
    icon: str
    detail: str = ""  # shown as a caption under the badge (e.g. the rebuild command)


_INDEX_BADGE = {"ready": ("green", "database"), "missing": ("red", "error"), "stale": ("orange", "warning")}


def sidebar_badges(ollama_ready: bool, model: str, statuses: list[IndexStatus],
                   reranker: str | None, ollama_message: str = "") -> list[StatusBadge]:
    out = [StatusBadge(f"Ollama · {model}", "green", "check_circle") if ollama_ready
           else StatusBadge("Ollama offline", "red", "error", ollama_message)]
    for s in statuses:
        color, icon = _INDEX_BADGE.get(s.state, ("gray", "help"))
        if s.state == "ready":
            count = s.message.split()[0]
            out.append(StatusBadge(f"{s.venue} · {count} chunks", color, icon))
        else:
            out.append(StatusBadge(f"{s.venue} · {s.state}", color, icon, s.message))
    out.append(StatusBadge("Reranker on", "green", "sort", reranker) if reranker
               else StatusBadge("Reranker off", "gray", "sort", "FAISS ranking only"))
    return out


HOW_IT_WORKS = [
    ("Plan", "account_tree", "Split the paper into sections and pick the checks for each."),
    ("Retrieve", "travel_explore", "Find the matching guideline passages (FAISS + reranker)."),
    ("Review", "rate_review", "llama3 comments and judges each check, quoting the paper."),
    ("Judge", "gavel", "Rule-based flags for contradictions and duplicates."),
    ("Score", "scoreboard", "Weighted pass rate from validated verdicts only."),
]
