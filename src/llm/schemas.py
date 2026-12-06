"""Pydantic models for every LLM output, plus evidence checks the JSON schema cannot express."""

from __future__ import annotations

import re
import unicodedata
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
    # Field order matters: the model should write its evidence before it decides. Ollama emits required
    # fields first (optional ones last), so paper_quote is required ("" when there is no quote).
    check_id: str
    paper_quote: str = Field(max_length=300, description="Verbatim quote from the section, or an empty string.")
    verdict: Literal["pass", "fail", "not_applicable"]
    guideline_chunk_id: str = Field(description="One of the bracketed guideline ids.")
    rationale: str = Field(min_length=5, max_length=300)


class ComplianceVerdicts(BaseModel):
    verdicts: list[CheckVerdict]


@dataclass(frozen=True)
class OutputContext:
    section_text: str
    allowed_chunk_ids: frozenset[str]
    expected_check_ids: frozenset[str] = field(default_factory=frozenset)
    paper_sections: frozenset[str] = field(default_factory=frozenset)  # canonical names of the whole paper


class InvalidOutput(ValueError):
    """LLM output parsed but failed an evidence check; the message is sent back on retry."""


_CHARS = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
})
_SOFT_HYPHEN = re.compile("­\\s*")
_BROKEN_HYPHEN = re.compile(r"(?<=\w)- (?=\w)")  # after whitespace collapse: "tokeni-\nzation" -> "tokeni- zation"
_EDGE = " \t\n\"'`.,;:!?…()[]"


def _norm(text: str) -> str:
    """NFKC (ligatures, non-breaking spaces), soft hyphens removed, quotes/dashes unified, case-folded,
    whitespace collapsed."""
    text = _SOFT_HYPHEN.sub("", unicodedata.normalize("NFKC", text))
    return " ".join(text.translate(_CHARS).casefold().split())


def _variants(text: str) -> set[str]:
    """A hyphen followed by a line break (or space) between letters is either line-end hyphenation
    ("tokeni-\\nzation") or a compound split at its own hyphen ("state-of-\\nthe-art"), so try both joins."""
    base = _norm(text)
    return {base, _BROKEN_HYPHEN.sub("", base), _BROKEN_HYPHEN.sub("-", base)}


def quote_in_text(quote: str, text: str) -> bool:
    quotes = {q.strip(_EDGE) for q in _variants(quote)} - {""}
    texts = _variants(text)
    return any(q in t for q in quotes for t in texts)


def _check_quote(where: str, quote: str, ctx: OutputContext) -> None:
    if quote and not quote_in_text(quote, ctx.section_text):
        raise InvalidOutput(
            f"{where}: paper_quote {quote[:80]!r} does not appear verbatim in the section. "
            "Copy the exact words from the section (no ellipsis) or leave it empty."
        )


def normalize_chunk_id(chunk_id: str | None, allowed: frozenset[str]) -> str | None:
    """Strip surrounding whitespace and square brackets (the prompt shows ids as "[arr:x#1]"), then add
    a missing "<venue>:" prefix when that, and only that, makes the id an allowed one."""
    if chunk_id is None:
        return None
    chunk_id = chunk_id.strip().strip("[]").strip()
    if chunk_id in allowed or ":" in chunk_id:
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


RejectReason = Literal["no_quote", "quote_not_in_section", "generic", "unknown_guideline_id"]

# A weakness that only says the section "could benefit from more/clearer ..." names no concrete problem.
_GENERIC_WEAKNESS = re.compile(
    r"\b(could|would|might|may)\s+(also\s+)?benefit\s+from\s+(a\s+|an\s+|some\s+)?"
    r"(more|clearer|better|additional|further|greater|deeper|extra|detailed)\b",
    re.IGNORECASE,
)


# Praise that fits any paper says nothing about this one.
_GENERIC_PRAISE = re.compile(
    r"\b(clean and easy to (read|follow)|easy to (read|follow|understand)|well[- ]written|"
    r"well[- ]organi[sz]ed|well[- ]structured|clear and concise|concise and clear|nicely written)\b",
    re.IGNORECASE,
)
# "Consider adding a brief abstract": a request to add a section, checked against the paper's sections.
_ADD_SECTION = re.compile(
    r"\b(add|adding|include|including|provide|providing|write|writing)\s+(an?\s+)?"
    r"((brief|short|concise|clear|separate|dedicated)\s+)?"
    r"(abstract|introduction|conclusions?|limitations|related[- ]work|references|acknowledg(e)?ments)\b",
    re.IGNORECASE,
)
_SECTION_WORD = {"abstract": "abstract", "introduction": "introduction", "conclusion": "conclusion",
                 "conclusions": "conclusion", "limitations": "limitations", "related work": "related_work",
                 "related-work": "related_work", "references": "references",
                 "acknowledgments": "acknowledgments", "acknowledgements": "acknowledgments"}


class RejectedComment(BaseModel):
    kind: str
    text: str
    paper_quote: str = ""
    reason: RejectReason
    detail: str = ""


@dataclass(frozen=True)
class ReviewSplit:
    """Each comment checked on its own: a rejected comment does not discard the others."""
    kept: list[ReviewComment]          # normalized
    rejected: list[RejectedComment]


def _comment_problem(c: ReviewComment, ctx: OutputContext) -> tuple[RejectReason, str] | None:
    if c.paper_quote and not quote_in_text(c.paper_quote, ctx.section_text):
        return "quote_not_in_section", f"paper_quote {c.paper_quote[:80]!r} does not appear verbatim in the section"
    if c.guideline_chunk_id is not None and c.guideline_chunk_id not in ctx.allowed_chunk_ids:
        return "unknown_guideline_id", f"guideline_chunk_id {c.guideline_chunk_id!r} is not one of the listed ids"
    if not c.paper_quote.strip():
        return "no_quote", f"a {c.kind} needs a verbatim paper_quote from the section"
    if _GENERIC_WEAKNESS.search(c.text):
        return "generic", f"a {c.kind} must be concrete, not that the section 'could benefit from' more"
    if _GENERIC_PRAISE.search(c.text):
        return "generic", f"a {c.kind} must say something specific to this paper, not generic praise"
    m = _ADD_SECTION.search(c.text)
    if m and _SECTION_WORD.get(m.group(5).lower()) in ctx.paper_sections:
        name = _SECTION_WORD[m.group(5).lower()]
        return "generic", f"suggests adding a {name.replace('_', ' ')} section, but the paper already has one"
    return None


def split_review(review: SectionReview, ctx: OutputContext) -> ReviewSplit:
    review = normalize_review(review, ctx)
    kept, rejected = [], []
    for c in review.comments:
        problem = _comment_problem(c, ctx)
        if problem is None:
            kept.append(c)
        else:
            rejected.append(RejectedComment(kind=c.kind, text=c.text, paper_quote=c.paper_quote,
                                            reason=problem[0], detail=problem[1]))
    return ReviewSplit(kept=kept, rejected=rejected)


def validate_review(review: SectionReview, ctx: OutputContext) -> None:
    """Reject (and so retry) only when comments were returned and none is usable."""
    split = split_review(review, ctx)
    if review.comments and not split.kept:
        reasons = "; ".join(f"comments[{n}] ({r.reason}): {r.detail}" for n, r in enumerate(split.rejected))
        raise InvalidOutput(f"no usable comment: {reasons}. Copy paper_quote word for word from the section.")


@dataclass(frozen=True)
class VerdictSplit:
    """Each verdict checked on its own: one bad verdict does not discard the others."""
    valid: list[CheckVerdict]      # normalized; at most one per expected check id
    invalid: dict[str, str]        # expected check id -> why it has no usable verdict
    ignored: list[str]             # check ids the model was not asked about


def _verdict_problem(x: CheckVerdict, ctx: OutputContext) -> str | None:
    if x.verdict == "pass" and not x.paper_quote.strip():
        return f"verdict {x.check_id}: a pass verdict needs a paper_quote showing the evidence"
    try:
        _check_quote(f"verdict {x.check_id}", x.paper_quote, ctx)
        _check_chunk(f"verdict {x.check_id}", x.guideline_chunk_id, ctx)
    except InvalidOutput as e:
        return str(e)
    return None


def split_verdicts(v: ComplianceVerdicts, ctx: OutputContext) -> VerdictSplit:
    v = normalize_verdicts(v, ctx)
    counts = Counter(x.check_id for x in v.verdicts)
    valid: list[CheckVerdict] = []
    invalid: dict[str, str] = {}
    ignored: list[str] = []
    for x in v.verdicts:
        if x.check_id not in ctx.expected_check_ids:
            ignored.append(x.check_id)
        elif counts[x.check_id] > 1:
            invalid[x.check_id] = f"verdict {x.check_id}: duplicate verdicts for this check"
        elif (problem := _verdict_problem(x, ctx)) is not None:
            invalid[x.check_id] = problem
        else:
            valid.append(x)
    for cid in sorted(ctx.expected_check_ids - set(counts)):
        invalid[cid] = f"verdict {cid}: no verdict returned for this check"
    return VerdictSplit(valid=valid, invalid=invalid, ignored=ignored)


def validate_verdicts(v: ComplianceVerdicts, ctx: OutputContext) -> None:
    """Reject (and so retry) only when no verdict at all is usable."""
    split = split_verdicts(v, ctx)
    if not split.valid:
        reasons = "; ".join(split.invalid.values()) or "no verdicts returned"
        raise InvalidOutput(f"no usable verdict: {reasons}. Give exactly one verdict per listed check id.")
