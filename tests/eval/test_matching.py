"""Expected-vs-raised matching. All data here is synthetic and lives only in this file."""

import pytest
from pydantic import ValidationError

from eval.matching import ExpectedFile, ExpectedIssue, PaperExpectation, RaisedIssue, match_paper, raised_issues


def _report(checks=(), sections=()) -> dict:
    """A minimal report JSON in the shape src.report.report_to_json writes."""
    return {"checks": list(checks), "sections": list(sections)}


def _check(check_id, verdict, section=None, rationale="synthetic rationale"):
    return {"check_id": check_id, "verdict": verdict, "evidence_section": section, "rationale": rationale,
            "method": "llm", "evidence_quote": "", "rule": "synthetic rule", "citation": ""}


def _section(name, label, comments):
    return {"name": name, "label": label, "errors": [],
            "comments": [{"kind": k, "text": t, "paper_quote": "", "guideline_chunk_id": None, "citation": ""}
                         for k, t in comments]}


def _paper(*issues: ExpectedIssue) -> PaperExpectation:
    return PaperExpectation(file="synthetic.pdf", venue="arr", expected_issues=list(issues))


def test_raised_issues_are_failed_checks_and_weakness_comments():
    report = _report(
        checks=[_check("X-01", "fail", "3 Experiments"), _check("X-02", "pass"),
                _check("X-03", "unverified"), _check("X-04", "not_applicable")],
        sections=[_section("experiments", "3 Experiments", [
            ("weakness", "Only one random seed is reported."),
            ("strength", "Clear description of the data."),
            ("suggestion", "Add a table of hyperparameters.")])],
    )
    raised = raised_issues(report)
    assert [(r.kind, r.ref) for r in raised] == [("check", "X-01"), ("comment", "3 Experiments: weakness 1")]
    assert raised[0].text == "synthetic rationale"
    assert raised[1].section == "experiments"
    assert raised[1].text == "Only one random seed is reported."


def test_check_id_match():
    raised = [RaisedIssue(kind="check", ref="X-01", section=None, text="missing limitations")]
    result = match_paper(_paper(ExpectedIssue(id="e1", check_id="X-01"),
                                ExpectedIssue(id="e2", check_id="X-02")), raised)
    assert result.found == ["e1"]
    assert result.missed == ["e2"]
    assert result.extra == []


def test_keyword_match_requires_section_and_all_keywords():
    raised = [RaisedIssue(kind="comment", ref="2 Method: weakness 1", section="methods",
                          text="The threshold is tuned on the test set.")]
    same_section_all = ExpectedIssue(id="ok", section="methods", keywords=["threshold", "test set"])
    one_missing = ExpectedIssue(id="partial", section="methods", keywords=["threshold", "seed"])
    wrong_section = ExpectedIssue(id="elsewhere", section="experiments", keywords=["threshold"])
    result = match_paper(_paper(same_section_all, one_missing, wrong_section), raised)
    assert result.found == ["ok"]
    assert result.missed == ["partial", "elsewhere"]


def test_keyword_match_case_insensitive():
    raised = [RaisedIssue(kind="comment", ref="2 Method: weakness 1", section="methods",
                          text="No ABLATION of the Filter is given.")]
    result = match_paper(_paper(ExpectedIssue(id="e1", section="Methods", keywords=["ablation", "FILTER"])), raised)
    assert result.found == ["e1"]


def test_section_may_be_written_as_heading_or_name():
    raised = [RaisedIssue(kind="comment", ref="Front matter: weakness 1", section="front_matter",
                          text="The title overstates the result."),
              RaisedIssue(kind="comment", ref="2 Method: weakness 1", section="methods",
                          text="The threshold choice is not justified.")]
    result = match_paper(_paper(ExpectedIssue(id="a", section="front matter", keywords=["title"]),
                                ExpectedIssue(id="b", section="2 Method", keywords=["threshold"])), raised)
    assert result.found == ["a", "b"]


def test_keyword_match_ignores_failed_checks():
    raised = [RaisedIssue(kind="check", ref="X-01", section="methods", text="threshold not justified")]
    result = match_paper(_paper(ExpectedIssue(id="e1", section="methods", keywords=["threshold"])), raised)
    assert result.found == []
    assert result.missed == ["e1"]
    assert [r.ref for r in result.extra] == ["X-01"]


def test_unmatched_raised_counted_as_extra():
    raised = [RaisedIssue(kind="check", ref="X-01", section=None, text="a"),
              RaisedIssue(kind="check", ref="X-09", section=None, text="b"),
              RaisedIssue(kind="comment", ref="2 Method: weakness 1", section="methods", text="Unrelated point.")]
    result = match_paper(_paper(ExpectedIssue(id="e1", check_id="X-01")), raised)
    assert result.found == ["e1"]
    assert [r.ref for r in result.extra] == ["X-09", "2 Method: weakness 1"]


def test_one_raised_issue_can_satisfy_two_expectations():
    raised = [RaisedIssue(kind="comment", ref="3 Experiments: weakness 1", section="experiments",
                          text="Results use one seed and no variance is reported.")]
    result = match_paper(_paper(ExpectedIssue(id="seed", section="experiments", keywords=["seed"]),
                                ExpectedIssue(id="var", section="experiments", keywords=["variance"])), raised)
    assert result.found == ["seed", "var"]
    assert result.extra == []


@pytest.mark.parametrize("kwargs", [
    {},                                                   # neither style
    {"section": "methods"},                               # section without keywords
    {"keywords": ["seed"]},                               # keywords without section
    {"section": "methods", "keywords": []},               # empty keywords
    {"check_id": "X-01", "section": "methods", "keywords": ["seed"]},  # both styles
])
def test_expected_issue_requires_check_id_or_keywords(kwargs):
    with pytest.raises(ValidationError):
        ExpectedIssue(id="e1", **kwargs)


def test_expected_file_parses_both_styles():
    data = {"papers": [{"file": "synthetic.pdf", "venue": "acm", "expected_issues": [
        {"id": "e1", "check_id": "X-01", "note": "synthetic"},
        {"id": "e2", "section": "limitations", "keywords": ["one language"]}]}]}
    parsed = ExpectedFile.model_validate(data)
    assert [i.id for i in parsed.papers[0].expected_issues] == ["e1", "e2"]


# ---------- keyword matching by word stem ----------

@pytest.mark.parametrize("words", [
    ("select", "selection", "selecting", "selected", "selects"),
    ("agree", "agreed", "agreement", "agreements"),
    ("large", "larger"),
    ("model", "models"),
])
def test_stem_groups_word_forms(words):
    from eval.matching import stem

    assert len({stem(w) for w in words}) == 1, {w: stem(w) for w in words}


def test_stem_leaves_short_words_alone():
    from eval.matching import stem

    assert stem("is") == "is" and stem("use") == "use"


def _kw_found(keywords, text):
    issue = ExpectedIssue(id="e", section="related work", keywords=keywords)
    raised = raised_issues(_report(sections=[_section("related_work", "2 Related work", [("weakness", text)])]))
    return match_paper(_paper(issue), raised).found == ["e"]


def test_keyword_matches_other_forms_of_the_word():
    assert _kw_found(["selection"], "The papers were selected informally.")
    assert _kw_found(["larger", "models"], "Only small models are tested; a large model may differ.")
    assert _kw_found(["agreement"], "Annotators' agreeing ratings are not measured.")


def test_stemmed_matching_still_accepts_every_strict_match():
    assert _kw_found(["agree"], "Inter-annotator disagreement is not reported.")  # substring, as before
    assert _kw_found(["Selection"], "No SELECTION criteria are given.")


def test_stemmed_keyword_needs_a_whole_word_form():
    assert not _kw_found(["selection"], "The selfie dataset is small.")
    assert not _kw_found(["larger"], "The lariat is unexplained.")


def test_multi_word_keyword_matches_consecutive_stems():
    assert _kw_found(["larger models"], "No evidence for large models is given.")
    assert not _kw_found(["larger models"], "Large datasets but small models.")


def test_matching_mode_is_named():
    from eval.matching import MATCHING

    assert MATCHING == "stemmed"
