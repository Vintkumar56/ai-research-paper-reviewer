from pathlib import Path

from src.config import Settings
from src.rag.checklist import load_checklist
from src.rag.corpus import checklist_chunks, corpus_fingerprint, load_corpus, official_chunks

FIXTURE_DIR = Path("tests/fixtures/checklists")


def test_checklist_chunks_ids_and_citation():
    cl = load_checklist("test", FIXTURE_DIR)
    chunks = checklist_chunks(cl, FIXTURE_DIR / "test.yaml")
    assert [c.chunk_id for c in chunks][:2] == ["arr:ARR-STRUCT-01", "arr:ARR-STRUCT-02"]
    assert chunks[0].kind == "checklist"
    assert chunks[0].citation.startswith("tests/fixtures/checklists/test.yaml § ")
    assert chunks[0].citation.endswith("Abstract")
    assert chunks[0].source_url == "https://example.org/formatting"


def _write_doc(path: Path) -> None:
    words = " ".join(f"word{i}" for i in range(250))
    path.write_text(f"# Formatting\n\n{words}\n\n## Limitations\n\n{words}\n", encoding="utf-8")


def test_official_chunks_windows(tmp_path):
    (tmp_path / "arr").mkdir()
    _write_doc(tmp_path / "arr" / "formatting.md")
    chunks = official_chunks("arr", tmp_path, url_for={"formatting.md": "https://example.org/formatting"})
    assert len(chunks) >= 3
    assert all(len(c.text.split()) <= 180 for c in chunks)
    assert chunks[0].section == "Formatting"
    assert chunks[-1].section == "Limitations"
    assert chunks[0].chunk_id == "arr:formatting#0"
    assert chunks[0].kind == "official"
    assert chunks[0].source_url == "https://example.org/formatting"


def test_official_chunks_numbered_plain_text_headings(tmp_path):
    (tmp_path / "acm").mkdir()
    body = " ".join(f"w{i}" for i in range(40))
    (tmp_path / "acm" / "guide.txt").write_text(f"2.14  Acknowledgments\n{body}\n", encoding="utf-8")
    chunks = official_chunks("acm", tmp_path)
    assert chunks[0].section == "2.14 Acknowledgments"


def test_load_corpus_without_raw_docs_uses_checklist_only(tmp_path):
    settings = Settings(checklist_dir=FIXTURE_DIR, raw_dir=tmp_path / "none")
    chunks = load_corpus("test", settings)
    assert {c.kind for c in chunks} == {"checklist"}
    assert len(chunks) == 4


def test_load_corpus_includes_official_docs(tmp_path):
    (tmp_path / "arr").mkdir()
    _write_doc(tmp_path / "arr" / "formatting.md")
    settings = Settings(checklist_dir=FIXTURE_DIR, raw_dir=tmp_path)
    chunks = load_corpus("test", settings)
    official = [c for c in chunks if c.kind == "official"]
    assert official and official[0].source_url == "https://example.org/formatting"


def test_fingerprint_changes_with_text_and_model():
    cl = load_checklist("test", FIXTURE_DIR)
    chunks = checklist_chunks(cl, FIXTURE_DIR / "test.yaml")
    fp = corpus_fingerprint(chunks, "m1")
    assert fp == corpus_fingerprint(chunks, "m1")
    assert fp != corpus_fingerprint(chunks, "m2")
    changed = [chunks[0].model_copy(update={"text": "edited"})] + chunks[1:]
    assert fp != corpus_fingerprint(changed, "m1")


def test_street_address_is_not_a_heading_and_menu_lines_dropped(tmp_path):
    (tmp_path / "acm").mkdir()
    body = " ".join(f"w{i}" for i in range(40))
    (tmp_path / "acm" / "page.txt").write_text(
        f"2.3  Top matter\n{body}\n1601 Broadway, 10th Floor New York\nAbout ACM\nMembership Benefits\nMyACM Sign In\n",
        encoding="utf-8",
    )
    chunks = official_chunks("acm", tmp_path)
    assert {c.section for c in chunks} == {"2.3 Top matter"}
    assert "Membership" not in " ".join(c.text for c in chunks)
