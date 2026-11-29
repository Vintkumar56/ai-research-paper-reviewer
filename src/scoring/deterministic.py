"""Checklist items that plain Python can check from the parsed paper."""

from __future__ import annotations

import re

from src.parsing.paper import ParsedPaper
from src.rag.checklist import ChecklistItem
from src.scoring.score import CheckResult

MIN_SECTION_WORDS = 30
FRONT_CHARS = 4000


def run_deterministic(item: ChecklistItem, paper: ParsedPaper, venue: str) -> CheckResult:
    spec = item.deterministic
    if spec is None:
        raise ValueError(f"{item.id} is not a deterministic item")
    p = spec.params
    base = dict(check_id=item.id, category=item.category, weight=item.weight,
                method="deterministic", guideline_chunk_id=f"{venue}:{item.id}")

    def result(verdict: str, rationale: str, quote: str = "", section: str | None = None) -> CheckResult:
        return CheckResult(**base, verdict=verdict, rationale=rationale,
                           evidence_quote=quote[:300], evidence_section=section)

    if spec.kind == "section_present":
        name = str(p["section"])
        matches = [s for s in paper.sections if s.name == name]
        if not matches:
            return result("fail", f"no '{name}' section found")
        best = max(matches, key=lambda s: len(s.text.split()))
        n = len(best.text.split())
        if n < MIN_SECTION_WORDS:
            return result("fail", f"section '{best.title}' has only {n} words", section=best.title)
        return result("pass", f"found section '{best.title}' ({n} words)", section=best.title)

    if spec.kind == "section_absent":
        name = str(p["section"])
        found = [s.title for s in paper.sections if s.name == name]
        if found:
            return result("fail", f"found section '{found[0]}'", section=found[0])
        return result("pass", f"no '{name}' section present")

    if spec.kind == "abstract_max_words":
        limit = int(p["max_words"])
        abstract = next((s for s in paper.sections if s.name == "abstract"), None)
        if abstract is None:
            return result("not_applicable", "no abstract found (checked separately)")
        n = len(abstract.text.split())
        return result("pass" if n <= limit else "fail", f"abstract has {n} words; limit {limit}",
                      section=abstract.title)

    if spec.kind == "front_matter_label":
        pattern = re.compile(str(p["pattern"]), re.IGNORECASE)
        front = "\n".join(s.text for s in paper.sections if s.name in ("front_matter", "abstract"))
        for text in (front, paper.text[:FRONT_CHARS]):
            m = pattern.search(text)
            if m:
                line_start = text.rfind("\n", 0, m.start()) + 1
                line_end = text.find("\n", m.end())
                line = text[line_start : line_end if line_end != -1 else len(text)].strip()
                return result("pass", f"found '{m.group(0)}' near the start of the paper", quote=line)
        return result("fail", f"no '{p['pattern']}' label found near the start of the paper")

    if spec.kind == "min_references":
        need = int(p["min"])
        n = len(paper.references)
        return result("pass" if n >= need else "fail", f"found {n} reference(s); need at least {need}")

    raise ValueError(f"unknown deterministic kind {spec.kind}")
