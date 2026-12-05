"""Match the issues a review raised against the issues the owner expected (eval/expected_issues.yaml).

An expected issue is found when either
- it names a `check_id` and that check failed, or
- it names a `section` and `keywords`, and a "weakness" comment on that section contains every keyword
  (case-insensitive).
Raised issues = failed checks + weakness comments. Raised issues that match no expectation are "extra".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator

from src.parsing.sections import canonical_name


class ExpectedIssue(BaseModel):
    id: str
    check_id: str | None = None
    section: str | None = None
    keywords: list[str] = []
    note: str = ""

    @model_validator(mode="after")
    def _one_match_style(self):
        by_check = self.check_id is not None
        by_keywords = self.section is not None or bool(self.keywords)
        if by_check == by_keywords:
            raise ValueError(f"expected issue '{self.id}': give either check_id, or section + keywords (not both)")
        if by_keywords and not (self.section and self.keywords):
            raise ValueError(f"expected issue '{self.id}': section and keywords must both be given")
        return self


class PaperExpectation(BaseModel):
    file: str
    venue: Literal["ieee", "acm", "arr"]
    expected_issues: list[ExpectedIssue]


class ExpectedFile(BaseModel):
    papers: list[PaperExpectation]


class RaisedIssue(BaseModel):
    kind: Literal["check", "comment"]
    ref: str
    section: str | None
    text: str


class ExpectedCheckVerdict(BaseModel):
    """What the review actually said about a check the owner expected to fail."""
    issue_id: str
    check_id: str
    verdict: str  # pass / fail / unverified / not_applicable, "missing" (not in report), "not saved"
    rationale: str
    evidence_section: str | None = None


class PaperEvalResult(BaseModel):
    file: str
    found: list[str]
    missed: list[str]
    extra: list[RaisedIssue]
    check_verdicts: list[ExpectedCheckVerdict] = []
    report_file: str | None = None  # saved report JSON, relative to the results file's folder


def raised_issues(report_json: dict) -> list[RaisedIssue]:
    """Failed checks, then weakness comments, from a report JSON written by src.report.report_to_json."""
    out = [RaisedIssue(kind="check", ref=c["check_id"], section=c.get("evidence_section"), text=c["rationale"])
           for c in report_json.get("checks", []) if c["verdict"] == "fail"]
    for s in report_json.get("sections", []):
        weaknesses = [c for c in s.get("comments", []) if c["kind"] == "weakness"]
        out += [RaisedIssue(kind="comment", ref=f"{s['label']}: weakness {n}", section=s["name"], text=c["text"])
                for n, c in enumerate(weaknesses, start=1)]
    return out


def _same_section(expected: str, raised: str | None) -> bool:
    """`expected` may be a section name ("methods", "front matter") or a heading ("2 Method")."""
    if raised is None:
        return False
    direct = "_".join(expected.casefold().split())
    return raised in (direct, canonical_name(expected))


def _matches(exp: ExpectedIssue, r: RaisedIssue) -> bool:
    if exp.check_id is not None:
        return r.kind == "check" and r.ref == exp.check_id.strip()
    text = r.text.casefold()
    return (r.kind == "comment" and _same_section(exp.section, r.section)
            and all(k.casefold() in text for k in exp.keywords))


def match_paper(exp: PaperExpectation, raised: list[RaisedIssue],
                already_found: frozenset[str] = frozenset()) -> PaperEvalResult:
    """`already_found`: issue ids counted as found even with no raised issue to match (used only when
    rematching old results whose matched raised issues were not saved)."""
    found, missed, used = [], [], set()
    for issue in exp.expected_issues:
        hits = [i for i, r in enumerate(raised) if _matches(issue, r)]
        (found if hits or issue.id in already_found else missed).append(issue.id)
        used.update(hits)
    extra = [r for i, r in enumerate(raised) if i not in used]
    return PaperEvalResult(file=exp.file, found=found, missed=missed, extra=extra)


def expected_check_verdicts(exp: PaperExpectation, report_json: dict) -> list[ExpectedCheckVerdict]:
    checks = {c["check_id"]: c for c in report_json.get("checks", [])}
    out = []
    for issue in exp.expected_issues:
        if issue.check_id is None:
            continue
        c = checks.get(issue.check_id.strip())
        if c is None:
            out.append(ExpectedCheckVerdict(issue_id=issue.id, check_id=issue.check_id,
                                            verdict="missing", rationale="check not in the report"))
        else:
            out.append(ExpectedCheckVerdict(issue_id=issue.id, check_id=issue.check_id, verdict=c["verdict"],
                                            rationale=c.get("rationale", ""),
                                            evidence_section=c.get("evidence_section")))
    return out


def evaluate_report(exp: PaperExpectation, report_json: dict) -> PaperEvalResult:
    result = match_paper(exp, raised_issues(report_json))
    return result.model_copy(update={"check_verdicts": expected_check_verdicts(exp, report_json)})


def evaluate_saved_result(exp: PaperExpectation, saved: dict) -> PaperEvalResult:
    """Rematch a results-file paper entry that has no saved report (results written before reports were
    saved). Its raised issues are rebuilt from `extra` plus one failed check per found check_id issue;
    found keyword issues stay found (their comment text was not saved). Exact as long as the new matching
    accepts everything the old one did."""
    found_before = set(saved.get("found", []))
    raised = [RaisedIssue.model_validate(x) for x in saved.get("extra", [])]
    verdicts, pinned = [], set()
    for issue in exp.expected_issues:
        if issue.check_id is not None:
            was_found = issue.id in found_before
            if was_found:
                raised.append(RaisedIssue(kind="check", ref=issue.check_id.strip(), section=None,
                                          text="(failed in the original run; rationale not saved)"))
            verdicts.append(ExpectedCheckVerdict(
                issue_id=issue.id, check_id=issue.check_id, verdict="fail" if was_found else "not saved",
                rationale="" if was_found else "report not saved with these results"))
        elif issue.id in found_before:
            pinned.add(issue.id)
    result = match_paper(exp, raised, already_found=frozenset(pinned))
    return result.model_copy(update={"check_verdicts": verdicts})
