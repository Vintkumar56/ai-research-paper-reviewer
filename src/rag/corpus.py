"""Guideline corpus: committed checklist items + locally downloaded official pages."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.config import Settings
from src.parsing.extract import extract_text
from src.rag.checklist import Checklist, load_checklist

WINDOW_WORDS = 180
OVERLAP_WORDS = 30
OFFICIAL_SUFFIXES = (".md", ".txt", ".pdf")
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\s+([A-Z][^.,]{0,70})$")
MIN_BODY_LINE_WORDS = 4  # shorter non-heading lines are site menus, page numbers, footers


class GuidelineChunk(BaseModel):
    chunk_id: str
    venue: str
    kind: Literal["checklist", "official"]
    source_file: str
    section: str
    text: str
    source_url: str | None = None

    @property
    def citation(self) -> str:
        return f"{self.source_file} § {self.section}"


def display_path(path: Path) -> str:
    """Repo-relative POSIX path when under the working directory, else absolute."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def checklist_chunks(cl: Checklist, path: Path) -> list[GuidelineChunk]:
    source = display_path(path)
    return [
        GuidelineChunk(
            chunk_id=f"{cl.venue}:{item.id}", venue=cl.venue, kind="checklist",
            source_file=source, section=item.source_section, text=item.rule,
            source_url=str(item.source_url),
        )
        for item in cl.items
    ]


def _heading(line: str) -> str | None:
    s = line.strip()
    m = _MD_HEADING.match(s)
    if m:
        return re.sub(r"[*_`]", "", m.group(1)).strip()
    m = _NUMBERED_HEADING.match(s)
    if m:
        return f"{m.group(1)} {' '.join(m.group(2).split())}"
    return None


def _blocks(text: str, default: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = [(default, [])]
    for line in text.splitlines():
        if line.strip().startswith("<!--"):
            continue
        h = _heading(line)
        if h:
            blocks.append((h, []))
        elif len(line.split()) >= MIN_BODY_LINE_WORDS:
            blocks[-1][1].extend(line.split())
    return [(h, words) for h, words in blocks if words]


def official_chunks(venue: str, raw_dir: Path, url_for: dict[str, str] | None = None) -> list[GuidelineChunk]:
    url_for = url_for or {}
    out: list[GuidelineChunk] = []
    folder = Path(raw_dir) / venue
    if not folder.is_dir():
        return out
    step = WINDOW_WORDS - OVERLAP_WORDS
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in OFFICIAL_SUFFIXES:
            continue
        text = extract_text(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8", errors="replace")
        n = 0
        for section, words in _blocks(text, default=path.stem):
            for start in range(0, len(words), step):
                window = words[start : start + WINDOW_WORDS]
                out.append(GuidelineChunk(
                    chunk_id=f"{venue}:{path.stem}#{n}", venue=venue, kind="official",
                    source_file=display_path(path), section=section, text=" ".join(window),
                    source_url=url_for.get(path.name),
                ))
                n += 1
                if start + WINDOW_WORDS >= len(words):
                    break
    return out


def load_corpus(venue: str, settings: Settings) -> list[GuidelineChunk]:
    cl = load_checklist(venue, settings.checklist_dir)
    path = Path(settings.checklist_dir) / f"{venue}.yaml"
    url_for = {s.save_as: str(s.url) for s in cl.sources}
    return checklist_chunks(cl, path) + official_chunks(cl.venue, settings.raw_dir, url_for)


def corpus_fingerprint(chunks: list[GuidelineChunk], embed_model: str) -> str:
    h = hashlib.sha256(embed_model.encode("utf-8"))
    for c in chunks:
        h.update(f"\n{c.chunk_id}\t{c.section}\t{c.text}".encode("utf-8"))
    return h.hexdigest()
