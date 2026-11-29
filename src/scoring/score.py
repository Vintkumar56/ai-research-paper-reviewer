"""CheckResult and the score: 100 x passed weight / applicable weight. No LLM-made numbers."""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel

from src.llm.schemas import CheckVerdict
from src.rag.checklist import ChecklistItem

Verdict = Literal["pass", "fail", "not_applicable", "unverified"]


class CheckResult(BaseModel):
    check_id: str
    category: str
    weight: int
    method: Literal["deterministic", "llm"]
    verdict: Verdict
    rationale: str
    evidence_quote: str = ""
    evidence_section: str | None = None
    guideline_chunk_id: str


class CategoryScore(BaseModel):
    score: float | None
    passed: int
    failed: int
    passed_weight: int
    applicable_weight: int


class ScoreReport(BaseModel):
    overall: CategoryScore
    by_category: dict[str, CategoryScore]
    unverified: list[str]
    not_applicable: list[str]


def _category_score(results: list[CheckResult]) -> CategoryScore:
    passed = [r for r in results if r.verdict == "pass"]
    failed = [r for r in results if r.verdict == "fail"]
    pw = sum(r.weight for r in passed)
    aw = pw + sum(r.weight for r in failed)
    return CategoryScore(
        score=round(100 * pw / aw, 1) if aw else None,
        passed=len(passed), failed=len(failed), passed_weight=pw, applicable_weight=aw,
    )


def compute_score(results: list[CheckResult]) -> ScoreReport:
    categories: dict[str, list[CheckResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)
    return ScoreReport(
        overall=_category_score(results),
        by_category={c: _category_score(rs) for c, rs in categories.items()},
        unverified=[r.check_id for r in results if r.verdict == "unverified"],
        not_applicable=[r.check_id for r in results if r.verdict == "not_applicable"],
    )


def merge_llm_verdicts(item: ChecklistItem, venue: str, verdicts: list[tuple[str, CheckVerdict]],
                       failed_sections: Sequence[str] = ()) -> CheckResult:
    """Combine one check's verdicts from several sections/parts.

    any pass -> pass; else, if any section's LLM output was invalid -> unverified
    (that section might have passed); else any fail -> fail; else n/a; none -> unverified.
    """
    base = dict(check_id=item.id, category=item.category, weight=item.weight, method="llm")
    own_chunk = f"{venue}:{item.id}"

    def from_verdict(label: str, v: CheckVerdict) -> CheckResult:
        return CheckResult(**base, verdict=v.verdict, rationale=v.rationale, evidence_quote=v.paper_quote,
                           evidence_section=label, guideline_chunk_id=v.guideline_chunk_id)

    for label, v in verdicts:
        if v.verdict == "pass":
            return from_verdict(label, v)
    if failed_sections:
        return CheckResult(**base, verdict="unverified", guideline_chunk_id=own_chunk,
                           rationale=f"LLM output invalid for: {', '.join(failed_sections)}")
    for wanted in ("fail", "not_applicable"):
        for label, v in verdicts:
            if v.verdict == wanted:
                return from_verdict(label, v)
    return CheckResult(**base, verdict="unverified", guideline_chunk_id=own_chunk,
                       rationale="no matching section found in paper")
