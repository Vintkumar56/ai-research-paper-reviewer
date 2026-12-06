from src.llm.schemas import CheckVerdict
from src.rag.checklist import ChecklistItem
from src.scoring.score import CheckResult, compute_score, merge_llm_verdicts


def res(check_id, verdict, weight, category="structure"):
    return CheckResult(check_id=check_id, category=category, weight=weight, method="llm",
                       verdict=verdict, rationale="r", guideline_chunk_id=f"arr:{check_id}")


ITEM = ChecklistItem(
    id="ARR-REPRO-05", category="ethics_reproducibility", rule="Hyperparameters are reported.",
    applies_to=["methods", "experiments"], method="llm", weight=2,
    source_url="https://example.org/c", source_section="C2",
)


def v(verdict, quote="", chunk="arr:ARR-REPRO-05", rationale="because"):
    return CheckVerdict(check_id="ARR-REPRO-05", verdict=verdict, paper_quote=quote,
                        guideline_chunk_id=chunk, rationale=rationale)


def test_compute_score_weighted_excludes_na_and_unverified():
    r = [res("A", "pass", 3), res("B", "pass", 1), res("C", "fail", 2), res("D", "not_applicable", 3), res("E", "unverified", 1)]
    s = compute_score(r)
    assert s.overall.score == 66.7
    assert s.overall.passed_weight == 4 and s.overall.applicable_weight == 6
    assert s.overall.passed == 2 and s.overall.failed == 1
    assert s.unverified == ["E"] and s.not_applicable == ["D"]


def test_compute_score_none_when_nothing_applicable():
    s = compute_score([res("A", "not_applicable", 2), res("B", "unverified", 1)])
    assert s.overall.score is None
    assert s.overall.applicable_weight == 0


def test_by_category_scores():
    s = compute_score([res("A", "pass", 2, "formatting"), res("B", "fail", 2, "formatting"),
                       res("C", "pass", 1, "structure"), res("D", "not_applicable", 1, "presentation")])
    assert s.by_category["formatting"].score == 50.0
    assert s.by_category["structure"].score == 100.0
    assert s.by_category["presentation"].score is None


def test_merge_llm_verdicts_across_parts():
    r = merge_llm_verdicts(ITEM, "arr", [("Methods (part 1/2)", v("fail")), ("Methods (part 2/2)", v("pass", "lr of 3e-5"))])
    assert r.verdict == "pass"
    assert r.evidence_quote == "lr of 3e-5"
    assert r.evidence_section == "Methods (part 2/2)"
    assert r.method == "llm" and r.weight == 2 and r.category == "ethics_reproducibility"


def test_merge_all_fail():
    r = merge_llm_verdicts(ITEM, "arr", [("Methods", v("fail", rationale="not given")), ("Experiments", v("not_applicable"))])
    assert r.verdict == "fail"
    assert r.rationale == "not given"
    assert r.evidence_section == "Methods"


def test_merge_all_not_applicable():
    assert merge_llm_verdicts(ITEM, "arr", [("Methods", v("not_applicable"))]).verdict == "not_applicable"


def test_merge_empty_is_unverified():
    r = merge_llm_verdicts(ITEM, "arr", [])
    assert r.verdict == "unverified"
    assert r.rationale == "no matching section found in paper"
    assert r.guideline_chunk_id == "arr:ARR-REPRO-05"


def test_merge_failed_sections_rationale():
    r = merge_llm_verdicts(ITEM, "arr", [], failed_sections=["Methods (part 1/2)"])
    assert r.verdict == "unverified"
    assert r.rationale == "LLM output invalid for: Methods (part 1/2)"


def test_merge_fail_with_a_failed_part_is_unverified_not_fail():
    r = merge_llm_verdicts(ITEM, "arr", [("Methods (part 2/2)", v("fail"))], failed_sections=["Methods (part 1/2)"])
    assert r.verdict == "unverified"
    assert "Methods (part 1/2)" in r.rationale


def test_merge_pass_wins_even_with_a_failed_part():
    r = merge_llm_verdicts(ITEM, "arr", [("Methods (part 2/2)", v("pass", "q"))], failed_sections=["Methods (part 1/2)"])
    assert r.verdict == "pass"
