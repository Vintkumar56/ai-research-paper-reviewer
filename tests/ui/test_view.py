"""Task C2: pure view helpers for the Streamlit app (no Streamlit runtime needed)."""

from src.rag.store import IndexMissingError, StaleIndexError
from src.ui.view import (
    category_label,
    checks_rows,
    index_statuses,
    score_cards,
    section_title,
    verdict_badge,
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


def test_checks_rows_are_markdown_with_badges_and_short_guideline_labels():
    rows = checks_rows(sample_report()["checks"])
    assert list(rows[1]) == ["Check", "Verdict", "Rationale", "Evidence", "Guideline"]
    assert rows[1]["Check"] == "`ARR‑REPRO‑02`"  # non-breaking hyphens: the id never wraps
    assert rows[1]["Verdict"] == verdict_badge("fail")
    assert rows[1]["Evidence"] == "“We use the A3DS dataset.” (2 Methods)"
    assert rows[1]["Guideline"] == "ARR · Responsible NLP Research checklist § B2. Licences and terms of use"
    assert rows[0]["Guideline"] == "arr.yaml, ARR-STRUCT-01"  # older reports: fall back to the citation
    assert rows[2]["Evidence"] == ""
    assert rows[3]["Verdict"] == verdict_badge("not_applicable")


def test_verdict_badges_have_distinct_colours_and_always_text():
    badges = {v: verdict_badge(v) for v in ("pass", "fail", "unverified", "not_applicable")}
    assert len({b.split("-badge")[0] for b in badges.values()}) == 4
    for verdict, label in (("pass", "pass"), ("fail", "fail"), ("unverified", "unverified"),
                           ("not_applicable", "n/a")):
        assert badges[verdict].endswith(f" {label}]")  # never colour alone


def test_checks_rows_escape_markdown_in_model_text():
    row = checks_rows([{"check_id": "X-1", "verdict": "fail", "rationale": "costs $5 *per* run [sic]",
                        "evidence_quote": "a_b", "evidence_section": "s", "citation": ""}])[0]
    assert row["Rationale"] == r"costs \$5 \*per\* run \[sic\]"
    assert row["Evidence"] == r"“a\_b” (s)"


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


# --- C5 design: chart data, badges, sidebar status, empty state ---------------------------------

def test_verdict_counts_per_category_from_the_checks():
    from src.ui.view import verdict_counts

    rows = verdict_counts(sample_report()["checks"])
    assert rows == [
        {"Category": "Structure", "Passed": 1, "Failed": 0, "Unverified": 0, "N/a": 0},
        {"Category": "Ethics & reproducibility", "Passed": 0, "Failed": 1, "Unverified": 1, "N/a": 1},
    ]


def test_comment_kind_badges_carry_text():
    from src.ui.view import kind_badge

    assert kind_badge("strength") == ":green-badge[:material/thumb_up: Strength]"
    assert kind_badge("weakness") == ":red-badge[:material/flag: Weakness]"
    assert kind_badge("suggestion") == ":blue-badge[:material/lightbulb: Suggestion]"


def test_sidebar_badges_for_ollama_indexes_and_reranker():
    from src.ui.view import IndexStatus, sidebar_badges

    statuses = [IndexStatus("IEEE", "ready", "39 guideline chunks"),
                IndexStatus("ARR", "stale", "out of date. Run: python scripts\build_index.py --venue arr")]
    up = sidebar_badges(True, "llama3", statuses, "cross-encoder/ms-marco-MiniLM-L6-v2")
    assert [(b.label, b.color) for b in up] == [
        ("Ollama · llama3", "green"), ("IEEE · 39 chunks", "green"), ("ARR · stale", "orange"),
        ("Reranker on", "green")]
    assert up[2].detail.endswith("--venue arr")
    down = sidebar_badges(False, "llama3", [], None)
    assert [(b.label, b.color) for b in down] == [("Ollama offline", "red"), ("Reranker off", "gray")]


def test_how_it_works_strip_has_five_steps():
    from src.ui.view import HOW_IT_WORKS

    assert [s[0] for s in HOW_IT_WORKS] == ["Plan", "Retrieve", "Review", "Judge", "Score"]
    assert all(icon and text for _, icon, text in HOW_IT_WORKS)


def test_every_score_card_has_a_progress_fraction():
    cards = score_cards(sample_report()["score"])
    assert cards[0].progress == 0.742
    assert cards[2].progress == 0.0  # none scored: an empty bar, next to "—" and "none scored"
