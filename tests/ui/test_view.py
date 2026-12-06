"""Task C2: pure view helpers for the Streamlit app (no Streamlit runtime needed)."""

from src.rag.store import IndexMissingError, StaleIndexError
from src.ui.view import (
    category_label,
    checks_rows,
    index_statuses,
    score_cards,
    section_title,
    verdict_style,
)
from tests.ui.report_fixture import sample_report


def test_score_cards_overall_first_with_check_counts():
    cards = score_cards(sample_report()["score"])
    assert [c.label for c in cards] == ["Overall", "Structure", "Ethics & reproducibility"]
    assert cards[0].value == "74.2"
    assert cards[0].detail == "12/16 passed"
    assert cards[1].detail == "4/5 passed"


def test_score_card_detail_is_short_enough_not_to_truncate():
    assert all(len(c.detail) <= 16 for c in score_cards(sample_report()["score"]))


def test_score_card_without_applicable_checks_shows_dash():
    card = score_cards(sample_report()["score"])[2]
    assert card.value == "—"
    assert card.detail == "none scored"


def test_category_label_known_and_unknown():
    assert category_label("ethics_reproducibility") == "Ethics & reproducibility"
    assert category_label("new_thing") == "New thing"


def test_checks_rows_carry_evidence_and_citation():
    rows = checks_rows(sample_report()["checks"])
    assert list(rows[1]) == ["Check", "Verdict", "Rationale", "Evidence quote", "Evidence section",
                             "Guideline", "Method"]
    assert rows[1]["Verdict"] == "fail"
    assert rows[1]["Evidence quote"] == "We use the A3DS dataset."
    assert rows[1]["Guideline"] == "arr.yaml, ARR-REPRO-02"
    assert rows[2]["Evidence section"] == ""  # None becomes empty text
    assert rows[3]["Verdict"] == "n/a"


def test_verdict_style_distinct_colours():
    styles = {v: verdict_style(v) for v in ("pass", "fail", "n/a", "unverified")}
    assert len(set(styles.values())) == 4
    assert all("background-color" in s for s in styles.values())
    assert verdict_style("something else") == ""


def test_section_title_counts_comments_and_problems():
    s1, s2 = sample_report()["sections"]
    assert section_title(s1) == "Abstract · 1 comment"
    assert section_title(s2) == "2 Methods (part 1/2) · 1 comment · 1 rejected · 1 LLM error"


def test_index_statuses_report_ok_missing_and_stale():
    class Store:
        manifest = {"count": 12}

    def store_for(venue):
        if venue == "acm":
            raise IndexMissingError("No guideline index for 'acm'. Run: python scripts\\build_index.py --venue acm")
        if venue == "arr":
            raise StaleIndexError("out of date. Run: python scripts\\build_index.py --venue arr")
        return Store()

    got = index_statuses(store_for, ("ieee", "acm", "arr"))
    assert [(s.venue, s.state) for s in got] == [("IEEE", "ready"), ("ACM", "missing"), ("ARR", "stale")]
    assert got[0].message == "12 guideline chunks"
    assert "build_index.py --venue arr" in got[2].message
