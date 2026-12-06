import json
from pathlib import Path

import pytest

from src.graph.state import NodeTiming, SectionOutcome
from src.llm.schemas import ReviewComment, SectionReview
from src.report import ARR_NOTE, render_markdown, report_to_json
from src.scoring.score import CheckResult, compute_score


def _result(check_id, verdict, method="llm", quote="", section=None):
    return CheckResult(check_id=check_id, category="ethics_reproducibility", weight=2, method=method,
                       verdict=verdict, rationale=f"rationale for {check_id}", evidence_quote=quote,
                       evidence_section=section, guideline_chunk_id=f"arr:{check_id}")


@pytest.fixture
def state(sample_paper):
    results = [
        _result("ARR-STRUCT-01", "pass", "deterministic"),
        _result("ARR-STRUCT-02", "fail", "deterministic"),
        _result("ARR-REPRO-01", "pass", quote="learning rate of 3e-5", section="2 Method"),
        _result("ARR-REPRO-02", "unverified"),
    ]
    review = SectionReview(comments=[ReviewComment(kind="weakness", text="Seeds are not reported here.",
                                                   paper_quote="learning rate", guideline_chunk_id="arr:ARR-REPRO-01")])
    return {
        "file_path": "C:/papers/my paper.pdf", "venue": "arr", "paper": sample_paper,
        "outcomes": [SectionOutcome(section=sample_paper.sections[2], passages=[], review=review, verdicts=[], errors=[])],
        "plan": [{"section": sample_paper.sections[2], "venue": "arr", "check_ids": ["ARR-REPRO-01"]},
                 {"section": sample_paper.sections[1], "venue": "arr", "check_ids": []}],
        "check_results": results, "score": compute_score(results),
        "timings": [NodeTiming(node="parse", label="parse", seconds=0.5),
                    NodeTiming(node="review_section", label="2 Method", seconds=3.0, lock_wait=1.25,
                               retrieval_s=0.75, llm_calls=2)],
    }


def test_report_every_failed_check_has_citation(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    fail_rows = [line for line in md.splitlines() if line.startswith("| ARR-STRUCT-02")]
    assert fail_rows
    for row in fail_rows:
        assert " § " in row and "tests/fixtures/checklists/test.yaml" in row


def test_report_lists_unverified(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    assert "Unverified" in md and "ARR-REPRO-02" in md.split("Unverified", 1)[1]


def test_report_has_no_numbers_not_in_state(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    assert f"{state['score'].overall.score}" in md
    assert f"{state['score'].overall.passed_weight}/{state['score'].overall.applicable_weight}" in md


def test_report_arr_header_has_anonymity_note(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    assert ARR_NOTE == ("ARR checks assume an anonymized review version; "
                        "camera-ready papers will fail anonymity checks by design.")
    assert ARR_NOTE in md.split("## Score", 1)[0]
    ieee_md = render_markdown({**state, "venue": "ieee"}, fixture_checklist, hash_store, settings)
    assert ARR_NOTE not in ieee_md


def test_report_shows_comments_with_quote_and_citation(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    assert "Seeds are not reported here." in md
    assert "learning rate" in md


def test_report_json_roundtrip(state, fixture_checklist, hash_store, settings):
    data = report_to_json(state, fixture_checklist, hash_store, settings)
    text = json.dumps(data)
    assert data["schema_version"] == 1
    assert data["score"]["overall"]["score"] == state["score"].overall.score
    assert {c["check_id"] for c in data["checks"]} == {r.check_id for r in state["check_results"]}
    assert data["sections"][0]["comments"][0]["kind"] == "weakness"
    assert data["sections"][0]["name"] == "methods"
    assert "my paper.pdf" in text


def test_report_counts_rejected_comments(state, fixture_checklist, hash_store, settings):
    from src.llm.schemas import RejectedComment

    o = state["outcomes"][0]
    state["outcomes"] = [o.model_copy(update={"rejected_comments": [
        RejectedComment(kind="weakness", text="The section could benefit from more detail.", reason="generic"),
        RejectedComment(kind="weakness", text="Seeds are missing.", reason="no_quote"),
    ]})]
    data = report_to_json(state, fixture_checklist, hash_store, settings)
    assert [r["reason"] for r in data["sections"][0]["rejected_comments"]] == ["generic", "no_quote"]
    assert data["comment_rejections"] == {"total": 2, "by_reason": {"generic": 1, "no_quote": 1}}
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    assert "Rejected comments: 2 (generic 1, no_quote 1)" in md


def test_report_shows_review_plan(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    plan = md.split("## Review plan", 1)[1].split("\n## ", 1)[0]
    assert "rule-based planner" in plan
    assert "| 2 Method | ARR-REPRO-01 |" in plan
    assert "| Abstract | (review only) |" in plan
    data = report_to_json(state, fixture_checklist, hash_store, settings)
    assert data["plan"][0] == {"section": "2 Method", "check_ids": ["ARR-REPRO-01"]}


def test_run_details_show_retrieval_apart(state, fixture_checklist, hash_store, settings):
    md = render_markdown(state, fixture_checklist, hash_store, settings)
    details = md.split("## Run details", 1)[1]
    assert "Retrieval (outside the lock, may overlap)" in details
    assert "| review_section | 2 Method | 3.0 | 0.75 | 1.25 | 2 |" in details


@pytest.mark.parametrize("venue, url, file, section, label", [
    ("ieee", "https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/structure-your-paper/",
     "data/guidelines/checklists/ieee.yaml", "Abstract", "IEEE · Structure your paper § Abstract"),
    ("arr", "https://aclrollingreview.org/cfp", "data/guidelines/raw/arr/cfp.md",
     "AI Writing/Coding Assistance Policy", "ARR · Call for Papers § AI Writing/Coding Assistance Policy"),
    ("acm", None, "data/guidelines/raw/acm/authorship-policy.md", "Use of generative AI",
     "ACM · ACM Policy on Authorship § Use of generative AI"),
])
def test_guideline_label_is_short_and_readable(venue, url, file, section, label):
    from src.rag.checklist import load_checklist
    from src.rag.corpus import GuidelineChunk
    from src.report import guideline_label

    checklist = load_checklist(venue, Path("data/guidelines/checklists"))
    chunk = GuidelineChunk(chunk_id=f"{venue}:x", venue=venue, kind="official", source_file=file,
                           section=section, text="t", source_url=url)
    assert guideline_label(chunk, checklist) == label


def test_guideline_label_shortens_long_sections_and_unknown_sources():
    from src.rag.checklist import load_checklist
    from src.rag.corpus import GuidelineChunk
    from src.report import guideline_label

    checklist = load_checklist("arr", Path("data/guidelines/checklists"))
    chunk = GuidelineChunk(chunk_id="arr:y", venue="arr", kind="official", source_file="data/x/my-notes.md",
                           section="B5. Did you provide documentation of the artifacts, e.g., coverage of domains?",
                           text="t")
    label = guideline_label(chunk, checklist)
    assert label.startswith("ARR · My notes § B5. Did you provide") and label.endswith("…")
    assert len(label) <= 80


def test_report_json_has_guideline_label_next_to_full_citation(state, fixture_checklist, hash_store, settings):
    data = report_to_json(state, fixture_checklist, hash_store, settings)
    cited = [c for c in data["checks"] if c["citation"]]
    assert cited and all(c["guideline_label"] and " § " in c["guideline_label"] for c in cited)
    assert all("tests/fixtures/checklists/test.yaml" in c["citation"] for c in cited)  # full path kept
    comments = [c for s in data["sections"] for c in s["comments"]]
    assert all("guideline_label" in c for c in comments)
