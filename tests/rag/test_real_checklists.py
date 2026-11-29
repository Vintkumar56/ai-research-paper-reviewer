"""Checks on the committed, owner-reviewed venue checklists."""

import re
from pathlib import Path

import pytest

from src.config import VENUES
from src.parsing.extract import extract_text
from src.rag.checklist import load_checklist

CHECKLIST_DIR = Path("data/guidelines/checklists")
RAW_DIR = Path("data/guidelines/raw")
PRESENT = [v for v in VENUES if (CHECKLIST_DIR / f"{v}.yaml").exists()]
# ACM's sources contain fewer text-checkable rules; owner decided 2026-11-29 not to pad it.
MIN_ITEMS = {"ieee": 12, "acm": 9, "arr": 12}


@pytest.mark.xfail(strict=True, reason="checklists are committed one at a time after owner review (Task A4)")
def test_all_three_checklists_exist():
    assert PRESENT == list(VENUES)


@pytest.mark.parametrize("venue", PRESENT)
def test_checklist_is_complete(venue):
    cl = load_checklist(venue, CHECKLIST_DIR)
    assert cl.venue == venue
    assert len(cl.items) >= MIN_ITEMS[venue]
    assert sum(i.method == "deterministic" for i in cl.items) >= 4
    assert all(i.source_url and i.source_section for i in cl.items)
    assert "AI-drafted" in cl.drafted_note and "reviewed by" in cl.drafted_note
    source_urls = {str(s.url) for s in cl.sources}
    assert all(str(i.source_url) in source_urls for i in cl.items)


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()


@pytest.mark.parametrize("venue", PRESENT)
def test_rules_are_paraphrased(venue):
    raw = [p for p in (RAW_DIR / venue).glob("*") if p.suffix.lower() in (".pdf", ".md", ".txt")]
    if not raw:
        pytest.skip(f"no official documents downloaded in {RAW_DIR / venue}")
    official = " ".join(_words(" ".join(extract_text(p) for p in raw)))
    for item in load_checklist(venue, CHECKLIST_DIR).items:
        w = _words(item.rule)
        for i in range(len(w) - 7):
            run = " ".join(w[i : i + 8])
            assert run not in official, f"{item.id} copies 8+ words verbatim: '{run}'"
