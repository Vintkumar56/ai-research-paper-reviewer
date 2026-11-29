"""Turn an uploaded paper file into plain text (Markdown headings where available)."""

from __future__ import annotations

from pathlib import Path

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".txt", ".md")
MIN_TEXT_CHARS = 200


class ExtractionError(Exception):
    """Base class for problems turning a file into text."""


class UnsupportedFormatError(ExtractionError):
    pass


class NoTextError(ExtractionError):
    pass


def _pdf_text(path: Path) -> str:
    import pymupdf4llm

    return pymupdf4llm.to_markdown(str(path), header=False, footer=False, use_ocr=False)


def _docx_text(path: Path) -> str:
    import docx

    parts = []
    for para in docx.Document(str(path)).paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style is not None else "") or ""
        parts.append(f"# {text}" if style.startswith("Heading") else text)
    return "\n\n".join(parts)


def extract_text(path: Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFormatError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_SUFFIXES)}"
        )
    if suffix == ".pdf":
        text = _pdf_text(path)
    elif suffix == ".docx":
        text = _docx_text(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise NoTextError("No extractable text found (scanned PDF?). OCR is not supported.")
    return text
