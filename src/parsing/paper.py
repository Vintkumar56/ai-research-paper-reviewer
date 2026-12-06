"""ParsedPaper: the extracted text, its sections and its real reference list."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from src.parsing.extract import extract_text
from src.parsing.references import extract_references
from src.parsing.sections import Section, split_sections


class ParsedPaper(BaseModel):
    text: str
    sections: list[Section]
    references: list[str]


def parse_paper(path: Path) -> ParsedPaper:
    text = extract_text(Path(path))
    sections = split_sections(text)
    return ParsedPaper(text=text, sections=sections, references=extract_references(sections))
