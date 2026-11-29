"""Split paper text into canonical sections and fit them to the LLM token budget."""

from __future__ import annotations

import math
import re

from pydantic import BaseModel

CANONICAL = (
    "front_matter", "abstract", "introduction", "related_work", "methods", "experiments",
    "discussion", "conclusion", "limitations", "ethics", "acknowledgments", "references",
    "appendix", "body", "other",
)

# Order matters: the first matching keyword wins.
_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("abstract", ("abstract",)),
    ("limitations", ("limitation",)),
    ("ethics", ("ethic", "broader impact")),
    ("acknowledgments", ("acknowledg",)),
    ("references", ("reference", "bibliography")),
    ("appendix", ("appendix", "supplementary")),
    ("related_work", ("related work", "background", "prior work", "literature")),
    ("introduction", ("introduction",)),
    ("conclusion", ("conclusion", "future work", "summary")),
    ("discussion", ("discussion",)),
    ("experiments", ("experiment", "result", "evaluation", "ablation", "analysis")),
    ("methods", ("method", "approach", "proposed", "model", "framework", "architecture")),
]

_KNOWN_ALONE = {
    "abstract", "references", "bibliography", "limitations", "acknowledgments",
    "acknowledgements", "acknowledgment", "acknowledgement", "ethics statement",
    "ethical considerations", "appendix", "introduction", "conclusion", "conclusions",
    "related work",
}

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_NUMBERED_TOP = re.compile(r"^(\d+|[IVX]+)\.?\s+[A-Za-z]")
_NUMBER_PREFIX = re.compile(r"^((\d+(\.\d+)*)|[IVX]+|[A-Z])\.?\s+")
CHARS_PER_TOKEN = 3.5


class Section(BaseModel):
    name: str
    title: str
    text: str
    part: int = 1
    total_parts: int = 1

    @property
    def label(self) -> str:
        if self.total_parts > 1:
            return f"{self.title} (part {self.part}/{self.total_parts})"
        return self.title


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _clean_heading(raw: str) -> str:
    return re.sub(r"[*_`]", "", raw).strip()


def _strip_number(heading: str) -> str:
    return _NUMBER_PREFIX.sub("", heading).strip()


def canonical_name(heading: str) -> str:
    h = _strip_number(_clean_heading(heading)).lower()
    for name, keys in _KEYWORDS:
        if any(k in h for k in keys):
            return name
    return "other"


def _is_known(heading: str) -> bool:
    h = _strip_number(heading).lower().rstrip(":")
    return h in _KNOWN_ALONE or h.startswith(("appendix", "supplementary material"))


def _is_numbered_top(heading: str) -> bool:
    return bool(_NUMBERED_TOP.match(heading)) and len(heading) <= 80


def _plain_heading(line: str) -> bool:
    """A non-markdown line that looks like a top-level heading."""
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if _is_known(s):
        return True
    return _is_numbered_top(s) and len(s.split()) <= 8 and not s.endswith((".", ",", ";"))


def split_sections(text: str) -> list[Section]:
    lines = text.splitlines()
    md = []  # (line_index, level, cleaned heading)
    for i, line in enumerate(lines):
        m = _MD_HEADING.match(line)
        if m:
            md.append((i, len(m.group(1)), _clean_heading(m.group(2))))

    if md:
        top = [(i, h) for i, _, h in md if _is_numbered_top(h) or _is_known(h)]
        if not top:
            counts: dict[int, int] = {}
            for _, lvl, _h in md:
                counts[lvl] = counts.get(lvl, 0) + 1
            repeated = [lvl for lvl, c in counts.items() if c >= 2]
            level = min(repeated) if repeated else min(counts)
            top = [(i, h) for i, lvl, h in md if lvl == level]
    else:
        top = [(i, line.strip()) for i, line in enumerate(lines) if _plain_heading(line)]

    if not top:
        return [Section(name="body", title="Body", text=text.strip())]

    sections: list[Section] = []
    front = "\n".join(lines[: top[0][0]]).strip()
    if front:
        sections.append(Section(name="front_matter", title="Front matter", text=front))
    for n, (idx, heading) in enumerate(top):
        end = top[n + 1][0] if n + 1 < len(top) else len(lines)
        body = "\n".join(lines[idx + 1 : end]).strip()
        sections.append(Section(name=canonical_name(heading), title=heading, text=body))
    return _infer_methods(sections)


def _infer_methods(sections: list[Section]) -> list[Section]:
    """ML papers often title their method section after the model ("3 BERT").
    An 'other' section after the introduction/related work and before the
    experiments is treated as methods, unless a methods section already exists."""
    names = [s.name for s in sections]
    if "methods" in names or "experiments" not in names:
        return sections
    starts = [i for i, n in enumerate(names) if n in ("introduction", "related_work")]
    if not starts:
        return sections
    first_exp = names.index("experiments")
    return [
        s.model_copy(update={"name": "methods"})
        if s.name == "other" and starts[0] < i < first_exp
        else s
        for i, s in enumerate(sections)
    ]


def _split_pieces(text: str, max_chars: int) -> list[tuple[str, str]]:
    """Break text into (piece, joiner) units each <= max_chars."""
    units: list[tuple[str, str]] = []
    for para in text.split("\n\n"):
        if len(para) <= max_chars:
            units.append((para, "\n\n"))
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            if len(sent) <= max_chars:
                units.append((sent, " "))
            else:
                units.extend((sent[i : i + max_chars], "") for i in range(0, len(sent), max_chars))
    return units


def fit_to_budget(sections: list[Section], budget: int) -> list[Section]:
    max_chars = math.floor(budget * CHARS_PER_TOKEN)
    out: list[Section] = []
    for sec in sections:
        if estimate_tokens(sec.text) <= budget:
            out.append(sec)
            continue
        chunks: list[str] = []
        current = ""
        for piece, joiner in _split_pieces(sec.text, max_chars):
            candidate = f"{current}{joiner}{piece}" if current else piece
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = piece
        if current:
            chunks.append(current)
        total = len(chunks)
        out.extend(
            sec.model_copy(update={"text": c, "part": k, "total_parts": total})
            for k, c in enumerate(chunks, start=1)
        )
    return out
