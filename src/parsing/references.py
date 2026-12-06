"""Extract the paper's own reference list (no invented citations)."""

from __future__ import annotations

import re

from src.parsing.sections import Section

MIN_REF_CHARS = 20


def extract_references(sections: list[Section]) -> list[str]:
    text = "\n".join(s.text for s in sections if s.name == "references")
    if not text.strip():
        return []
    if re.search(r"^\s*\[\d+\]", text, re.M):
        parts = re.split(r"^\s*(?=\[\d+\])", text, flags=re.M)
    elif re.search(r"^\s*[-•*]\s", text, re.M):
        parts = [re.sub(r"^[-•*]\s+", "", p.strip()) for p in re.split(r"^\s*(?=[-•*]\s)", text, flags=re.M)]
    elif re.search(r"^\s*\d+\.\s", text, re.M):
        parts = re.split(r"^\s*(?=\d+\.\s)", text, flags=re.M)
    else:
        parts = re.split(r"\n\s*\n", text)
    refs = [" ".join(p.split()) for p in parts]
    return [r for r in refs if len(r) >= MIN_REF_CHARS]
