"""Prompts for the two per-section LLM calls. Each prompt carries ONE section only."""

from __future__ import annotations

from src.parsing.sections import Section
from src.rag.checklist import ChecklistItem
from src.rag.store import RetrievedPassage

VENUE_NAMES = {"ieee": "IEEE conference", "acm": "ACM", "arr": "ACL Rolling Review (ARR)"}

_EVIDENCE_RULES = (
    "Evidence rules:\n"
    "- paper_quote must be copied verbatim (word for word) from the SECTION TEXT (at most 300 characters, "
    "no ellipsis, no paraphrase), or left empty.\n"
    "- guideline_chunk_id must be one of the ids shown in square brackets in GUIDELINE PASSAGES.\n"
    "- Only use information that is in the section text. Do not guess about other sections.\n"
    "- Reply with JSON only."
)


def render_passages(passages: list[RetrievedPassage]) -> str:
    return "\n".join(f"[{p.chunk.chunk_id}] ({p.chunk.citation}) {p.chunk.text}" for p in passages)


def _section_block(section: Section) -> str:
    return f"SECTION: {section.label}\nSECTION TEXT:\n<<<\n{section.text}\n>>>"


def review_messages(section: Section, passages: list[RetrievedPassage], venue: str) -> tuple[str, str]:
    system = (
        f"You are a careful peer reviewer for {VENUE_NAMES.get(venue, venue)} submissions. "
        "You are shown ONE section of a paper and some author-guideline passages.\n"
        "Write at most 6 comments about this section only. Each comment has a kind "
        "(strength, weakness or suggestion), a specific text, a supporting quote and, when the comment "
        "is about a guideline, the id of that guideline passage (otherwise null).\n"
        + _EVIDENCE_RULES
    )
    user = f"GUIDELINE PASSAGES:\n{render_passages(passages)}\n\n{_section_block(section)}"
    return system, user


def compliance_messages(section: Section, checks: list[ChecklistItem], passages: list[RetrievedPassage],
                        venue: str) -> tuple[str, str]:
    system = (
        f"You check ONE section of a paper against {VENUE_NAMES.get(venue, venue)} checklist rules.\n"
        "Give exactly one verdict for every check id listed under CHECKS, and no others:\n"
        "- pass: this section meets the rule; paper_quote must show the evidence.\n"
        "- fail: the rule applies to this section but is not met.\n"
        "- not_applicable: the rule cannot apply to what this section covers.\n"
        "Cite the guideline passage you relied on (each check's own rule is listed as a passage). "
        "Keep the rationale to one or two sentences. Do not output ratings or numbers of any kind.\n"
        + _EVIDENCE_RULES
    )
    check_lines = "\n".join(f"- {c.id} (rule passage [{venue}:{c.id}]): {c.rule}" for c in checks)
    user = (
        f"CHECKS:\n{check_lines}\n\nGUIDELINE PASSAGES:\n{render_passages(passages)}\n\n"
        f"{_section_block(section)}"
    )
    return system, user
