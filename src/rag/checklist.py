"""Venue checklists: each item is one rubric check with its guideline source."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, HttpUrl, model_validator

from src.parsing.sections import CANONICAL

Category = Literal["formatting", "structure", "ethics_reproducibility", "presentation"]
DeterministicKind = Literal[
    "section_present", "section_absent", "abstract_max_words", "front_matter_label", "min_references"
]
MAX_LLM_ITEMS_PER_SECTION = 8
_PREFIX = {"ieee": "IEEE", "acm": "ACM", "arr": "ARR"}


class DeterministicSpec(BaseModel):
    kind: DeterministicKind
    params: dict[str, str | int]


class ChecklistItem(BaseModel):
    id: str = Field(pattern=r"^(IEEE|ACM|ARR)-[A-Z]+-\d{2}$")
    category: Category
    rule: str = Field(min_length=5, max_length=300)
    applies_to: list[str] = Field(min_length=1)
    method: Literal["deterministic", "llm"]
    deterministic: DeterministicSpec | None = None
    weight: int = Field(ge=1, le=3)
    source_url: HttpUrl
    source_section: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "ChecklistItem":
        if (self.method == "deterministic") != (self.deterministic is not None):
            raise ValueError(f"{self.id}: 'deterministic' spec is required for deterministic items and forbidden for llm items")
        if self.method == "llm" and "paper" in self.applies_to:
            raise ValueError(f"{self.id}: llm items must name sections, not 'paper'")
        for name in self.applies_to:
            if name != "paper" and name not in CANONICAL:
                raise ValueError(f"{self.id}: unknown section '{name}'")
        return self


class Source(BaseModel):
    title: str
    url: HttpUrl
    save_as: str
    notes: str = ""


class Checklist(BaseModel):
    venue: Literal["ieee", "acm", "arr"]
    title: str
    drafted_note: str
    sources: list[Source]
    items: list[ChecklistItem]

    @model_validator(mode="after")
    def _checks(self) -> "Checklist":
        ids = [i.id for i in self.items]
        dupes = [i for i, c in Counter(ids).items() if c > 1]
        if dupes:
            raise ValueError(f"duplicate item ids: {dupes}")
        prefix = _PREFIX[self.venue]
        wrong = [i for i in ids if not i.startswith(prefix + "-")]
        if wrong:
            raise ValueError(f"item id prefix must be '{prefix}-' for venue {self.venue}: {wrong}")
        per_section = Counter(s for i in self.items if i.method == "llm" for s in i.applies_to)
        over = {s: n for s, n in per_section.items() if n > MAX_LLM_ITEMS_PER_SECTION}
        if over:
            raise ValueError(f"at most {MAX_LLM_ITEMS_PER_SECTION} llm items per section; got {over}")
        return self


def load_checklist(venue: str, checklist_dir: Path) -> Checklist:
    path = Path(checklist_dir) / f"{venue}.yaml"
    return Checklist.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
