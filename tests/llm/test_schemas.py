import pytest
from pydantic import ValidationError

from src.llm.schemas import (
    CheckVerdict,
    ComplianceVerdicts,
    InvalidOutput,
    OutputContext,
    ReviewComment,
    SectionReview,
    quote_in_text,
    validate_review,
    validate_verdicts,
)

SECTION = (
    "We fine-tune the model with a learning rate of 3e-5 for 4 epochs.\n"
    "Hyperparameters were selected on the development set."
)
CTX = OutputContext(
    section_text=SECTION,
    allowed_chunk_ids=frozenset({"arr:ARR-REPRO-05", "arr:cfp#3"}),
    expected_check_ids=frozenset({"ARR-REPRO-05", "ARR-REPRO-06"}),
)


def _v(check_id, verdict="pass", quote="learning rate of 3e-5", chunk="arr:ARR-REPRO-05"):
    return CheckVerdict(check_id=check_id, verdict=verdict, paper_quote=quote,
                        guideline_chunk_id=chunk, rationale="Stated in the section.")


def test_schema_json_has_required_fields():
    required = CheckVerdict.model_json_schema()["required"]
    assert {"check_id", "verdict", "guideline_chunk_id", "rationale"} <= set(required)


def test_quote_in_text_tolerates_whitespace_and_case():
    assert quote_in_text('"We fine-tune   the MODEL with a learning rate"', SECTION)
    assert quote_in_text("selected on the\ndevelopment set.", SECTION)
    assert not quote_in_text("learning rate of 5e-5", SECTION)
    assert not quote_in_text("", SECTION)


def test_validate_verdicts_accepts_good_output():
    validate_verdicts(ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05"), _v("ARR-REPRO-06", "fail", "")]), CTX)


def test_validate_verdicts_rejects_fabricated_quote():
    out = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05", quote="we used five random seeds"), _v("ARR-REPRO-06", "fail", "")])
    with pytest.raises(InvalidOutput, match="paper_quote"):
        validate_verdicts(out, CTX)


def test_validate_verdicts_rejects_unknown_chunk_id():
    out = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05", chunk="arr:made-up#9"), _v("ARR-REPRO-06", "fail", "")])
    with pytest.raises(InvalidOutput, match="arr:made-up#9"):
        validate_verdicts(out, CTX)


def test_validate_verdicts_rejects_missing_and_extra_check_ids():
    with pytest.raises(InvalidOutput, match="missing.*ARR-REPRO-06"):
        validate_verdicts(ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05")]), CTX)
    extra = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05"), _v("ARR-REPRO-06", "fail", ""), _v("ARR-XX-01", "fail", "")])
    with pytest.raises(InvalidOutput, match="unexpected.*ARR-XX-01"):
        validate_verdicts(extra, CTX)
    dup = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05"), _v("ARR-REPRO-05"), _v("ARR-REPRO-06", "fail", "")])
    with pytest.raises(InvalidOutput, match="duplicate"):
        validate_verdicts(dup, CTX)


def test_pass_requires_quote():
    out = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05", quote=""), _v("ARR-REPRO-06", "fail", "")])
    with pytest.raises(InvalidOutput, match="pass.*quote"):
        validate_verdicts(out, CTX)


def test_fail_without_quote_ok():
    validate_verdicts(ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05", "fail", ""), _v("ARR-REPRO-06", "not_applicable", "")]), CTX)


def test_validate_review_rejects_unknown_chunk_id():
    review = SectionReview(comments=[ReviewComment(kind="weakness", text="No variance is reported here.",
                                                   paper_quote="4 epochs", guideline_chunk_id="ieee:nope")])
    with pytest.raises(InvalidOutput, match="ieee:nope"):
        validate_review(review, CTX)


def test_validate_review_rejects_fabricated_quote_and_accepts_good():
    bad = SectionReview(comments=[ReviewComment(kind="weakness", text="Seeds are not reported.", paper_quote="five seeds")])
    with pytest.raises(InvalidOutput, match="paper_quote"):
        validate_review(bad, CTX)
    good = SectionReview(comments=[ReviewComment(kind="strength", text="Tuning split is stated clearly.",
                                                 paper_quote="selected on the development set", guideline_chunk_id="arr:cfp#3")])
    validate_review(good, CTX)


def test_review_comment_max_six():
    c = ReviewComment(kind="suggestion", text="Add error bars to the table.")
    with pytest.raises(ValidationError):
        SectionReview(comments=[c] * 7)


def test_normalize_chunk_id_adds_missing_venue_prefix_only_when_allowed():
    from src.llm.schemas import normalize_chunk_id

    allowed = frozenset({"arr:ARR-REPRO-05", "arr:cfp#3"})
    assert normalize_chunk_id("ARR-REPRO-05", allowed) == "arr:ARR-REPRO-05"
    assert normalize_chunk_id("cfp#3", allowed) == "arr:cfp#3"
    assert normalize_chunk_id("arr:cfp#3", allowed) == "arr:cfp#3"
    assert normalize_chunk_id("ARR-NOPE-01", allowed) == "ARR-NOPE-01"   # prefixed id not allowed: unchanged
    assert normalize_chunk_id("acm:cfp#3", allowed) == "acm:cfp#3"       # wrong venue is not "missing prefix"
    assert normalize_chunk_id(None, allowed) is None


def test_validation_accepts_and_normalizes_unprefixed_ids():
    from src.llm.schemas import normalize_review, normalize_verdicts

    out = ComplianceVerdicts(verdicts=[_v("ARR-REPRO-05", chunk="ARR-REPRO-05"), _v("ARR-REPRO-06", "fail", "", chunk="cfp#3")])
    validate_verdicts(out, CTX)
    assert [v.guideline_chunk_id for v in normalize_verdicts(out, CTX).verdicts] == ["arr:ARR-REPRO-05", "arr:cfp#3"]
    assert out.verdicts[0].guideline_chunk_id == "ARR-REPRO-05"  # the original is not mutated

    review = SectionReview(comments=[ReviewComment(kind="strength", text="Tuning split is stated clearly.",
                                                   guideline_chunk_id="cfp#3")])
    validate_review(review, CTX)
    assert normalize_review(review, CTX).comments[0].guideline_chunk_id == "arr:cfp#3"
