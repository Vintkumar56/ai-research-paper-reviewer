"""Pydantic models for every LLM output, plus evidence checks the JSON schema cannot express."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field


class ReviewComment(BaseModel):
    kind: Literal["strength", "weakness", "suggestion"]
    text: str = Field(min_length=10, max_length=500)
    paper_quote: str = Field(default="", max_length=300, description="Verbatim quote from the section, or empty.")
    guideline_chunk_id: str | None = Field(default=None, description="One of the bracketed guideline ids, or null.")


class SectionReview(BaseModel):
    comments: list[ReviewComment] = Field(max_length=6)


class CheckVerdict(BaseModel):
    check_id: str
    verdict: Literal["pass", "fail", "not_applicable"]
    paper_quote: str = Field(default="", max_length=300, description="Verbatim quote from the section.")
    guideline_chunk_id: str = Field(description="One of the bracketed guideline ids.")
    rationale: str = Field(min_length=5, max_length=300)


class ComplianceVerdicts(BaseModel):
    verdicts: list[CheckVerdict]


@dataclass(frozen=True)
class OutputContext:
    section_text: str
    allowed_chunk_ids: frozenset[str]
    expected_check_ids: frozenset[str] = field(default_factory=frozenset)


class InvalidOutput(ValueError):
    """LLM output parsed but failed an evidence check; the message is sent back on retry."""


_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
_EDGE = " \t\n\"'`.,;:!?…()[]"


def _norm(text: str) -> str:
    return " ".join(text.translate(_QUOTES).casefold().split())


def quote_in_text(quote: str, text: str) -> bool:
    q = _norm(quote).strip(_EDGE)
    return bool(q) and q in _norm(text)


def _check_quote(where: str, quote: str, ctx: OutputContext) -> None:
    if quote and not quote_in_text(quote, ctx.section_text):
        raise InvalidOutput(
            f"{where}: paper_quote {quote[:80]!r} does not appear verbatim in the section. "
            "Copy the exact words from the section (no ellipsis) or leave it empty."
        )


def normalize_chunk_id(chunk_id: str | None, allowed: frozenset[str]) -> str | None:
    """Add a missing "<venue>:" prefix when that, and only that, makes the id an allowed one."""
    if chunk_id is None or chunk_id in allowed or ":" in chunk_id:
        return chunk_id
    matches = [a for a in allowed if a.partition(":")[2] == chunk_id]
    return matches[0] if len(matches) == 1 else chunk_id


def normalize_review(review: SectionReview, ctx: OutputContext) -> SectionReview:
    return review.model_copy(update={"comments": [
        c.model_copy(update={"guideline_chunk_id": normalize_chunk_id(c.guideline_chunk_id, ctx.allowed_chunk_ids)})
        for c in review.comments
    ]})


def normalize_verdicts(v: ComplianceVerdicts, ctx: OutputContext) -> ComplianceVerdicts:
    return v.model_copy(update={"verdicts": [
        x.model_copy(update={"guideline_chunk_id": normalize_chunk_id(x.guideline_chunk_id, ctx.allowed_chunk_ids)})
        for x in v.verdicts
    ]})


def _check_chunk(where: str, chunk_id: str | None, ctx: OutputContext) -> None:
    if chunk_id is not None and chunk_id not in ctx.allowed_chunk_ids:
        raise InvalidOutput(
            f"{where}: guideline_chunk_id {chunk_id!r} is not one of the listed ids: "
            f"{sorted(ctx.allowed_chunk_ids)}"
        )


def validate_review(review: SectionReview, ctx: OutputContext) -> None:
    review = normalize_review(review, ctx)
    for n, c in enumerate(review.comments):
        _check_quote(f"comments[{n}]", c.paper_quote, ctx)
        _check_chunk(f"comments[{n}]", c.guideline_chunk_id, ctx)


def validate_verdicts(v: ComplianceVerdicts, ctx: OutputContext) -> None:
    v = normalize_verdicts(v, ctx)
    ids = [x.check_id for x in v.verdicts]
    dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
    if dupes:
        raise InvalidOutput(f"duplicate verdicts for check ids {dupes}; give exactly one per check")
    missing = sorted(ctx.expected_check_ids - set(ids))
    if missing:
        raise InvalidOutput(f"missing verdicts for check ids {missing}")
    extra = sorted(set(ids) - ctx.expected_check_ids)
    if extra:
        raise InvalidOutput(f"unexpected check ids {extra}; only judge {sorted(ctx.expected_check_ids)}")
    for x in v.verdicts:
        where = f"verdict {x.check_id}"
        if x.verdict == "pass" and not x.paper_quote.strip():
            raise InvalidOutput(f"{where}: a pass verdict needs a paper_quote showing the evidence")
        _check_quote(where, x.paper_quote, ctx)
        _check_chunk(where, x.guideline_chunk_id, ctx)
