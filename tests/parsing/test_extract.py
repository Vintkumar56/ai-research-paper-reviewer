from pathlib import Path

import docx
import pymupdf
import pytest

from src.parsing.extract import NoTextError, UnsupportedFormatError, extract_text

PARAGRAPH = (
    "We study how retrieval of venue guidelines changes automated review quality. "
    "Our method splits each paper into sections and checks each one against rules "
    "drawn from official author instructions, citing the passage it relied on."
)


def _make_pdf(path: Path, lines: list[str]) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 16
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_text_extracted(tmp_path):
    words = PARAGRAPH.split()
    lines = ["Introduction"] + [" ".join(words[i : i + 10]) for i in range(0, len(words), 10)]
    pdf = _make_pdf(tmp_path / "my paper.pdf", lines)
    text = extract_text(pdf)
    assert "Introduction" in text
    assert "venue guidelines" in text


def test_docx_heading_becomes_markdown_heading(tmp_path):
    d = docx.Document()
    d.add_heading("Methods", level=1)
    d.add_paragraph(PARAGRAPH)
    path = tmp_path / "paper with space.docx"
    d.save(str(path))
    text = extract_text(path)
    assert "# Methods" in text
    assert "official author instructions" in text


def test_txt_read_utf8(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("Résumé\n\n" + PARAGRAPH, encoding="utf-8")
    assert "Résumé" in extract_text(path)


def test_scanned_pdf_raises_no_text_error(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    path = tmp_path / "scanned.pdf"
    doc.save(str(path))
    doc.close()
    with pytest.raises(NoTextError):
        extract_text(path)


def test_unsupported_suffix(tmp_path):
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"not really")
    with pytest.raises(UnsupportedFormatError):
        extract_text(path)
