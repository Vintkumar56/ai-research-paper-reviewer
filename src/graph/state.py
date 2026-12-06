"""Graph state. List fields written by parallel/fan-out nodes use the `operator.add` reducer."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel

from src.llm.schemas import CheckVerdict, RejectedComment, SectionReview
from src.parsing.paper import ParsedPaper
from src.parsing.sections import Section
from src.rag.store import RetrievedPassage
from src.scoring.score import CheckResult, ScoreReport


class NodeTiming(BaseModel):
    """`seconds` is time doing the step's own work. For review_section that is the time holding the
    LLM lock, so these intervals never overlap and the sum of `seconds` never counts the same wall-clock
    time twice. Two things are reported apart because they can overlap another section's LLM work:
    `retrieval_s` (guideline retrieval, done before taking the lock) and `lock_wait`."""
    node: str
    label: str
    seconds: float
    lock_wait: float = 0.0
    retrieval_s: float = 0.0
    llm_calls: int = 0


class SectionTask(TypedDict):
    """One planned sub-task: review `section` and judge exactly `check_ids` (the venue's LLM checks
    whose `applies_to` names this section)."""
    section: Section
    venue: str
    check_ids: list[str]
    paper_sections: NotRequired[list[str]]  # canonical names of every section in the paper


class SectionOutcome(BaseModel):
    section: Section
    passages: list[RetrievedPassage]
    review: SectionReview | None
    verdicts: list[CheckVerdict]
    errors: list[str]
    compliance_failed: bool = False  # a whole compliance call failed (its checks are in invalid_checks)
    invalid_checks: dict[str, str] = {}  # check id -> why this section has no validated verdict for it
    rejected_comments: list[RejectedComment] = []  # review comments dropped by split_review (with reasons)
    model: str | None = None  # the model that produced this section (the fallback when it was used)


class JudgeFlag(BaseModel):
    """A problem the judge found in the combined output. Flags are reported; they never change the score."""
    kind: Literal["contradiction", "duplicate_weakness", "failed_section", "fallback_model"]
    sections: list[str]
    message: str
    check_id: str | None = None


class ReviewState(TypedDict, total=False):
    file_path: str
    venue: str
    paper: ParsedPaper
    plan: list[SectionTask]
    outcomes: Annotated[list[SectionOutcome], operator.add]
    check_results: list[CheckResult]
    judge_flags: list[JudgeFlag]
    score: ScoreReport
    report_markdown: str
    report_json: dict
    timings: Annotated[list[NodeTiming], operator.add]
