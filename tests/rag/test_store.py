from pathlib import Path

import pytest

from src.rag.checklist import load_checklist
from src.rag.corpus import checklist_chunks, corpus_fingerprint
from src.rag.store import GuidelineStore, IndexMissingError, StaleIndexError, build_index
from tests.fakes import HashEmbedder

FIXTURE_DIR = Path("tests/fixtures/checklists")


@pytest.fixture
def chunks():
    cl = load_checklist("test", FIXTURE_DIR)
    return checklist_chunks(cl, FIXTURE_DIR / "test.yaml")


def test_build_and_search_roundtrip(tmp_path, chunks):
    vdir = tmp_path / "with space"
    emb = HashEmbedder()
    out = build_index("arr", chunks, emb, vdir)
    assert (out / "index.faiss").exists() and (out / "chunks.json").exists() and (out / "manifest.json").exists()
    store = GuidelineStore.load("arr", vdir, emb, expected_fingerprint=corpus_fingerprint(chunks, emb.name))
    target = chunks[2]
    hits = store.search(target.text, k=3)
    assert hits[0].chunk.chunk_id == target.chunk_id
    assert len(hits) == 3
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert store.get(target.chunk_id).text == target.text


def test_search_k_larger_than_corpus(tmp_path, chunks):
    emb = HashEmbedder()
    build_index("arr", chunks, emb, tmp_path)
    store = GuidelineStore.load("arr", tmp_path, emb)
    assert len(store.search("abstract", k=50)) == len(chunks)


def test_get_unknown_chunk_raises(tmp_path, chunks):
    emb = HashEmbedder()
    build_index("arr", chunks, emb, tmp_path)
    with pytest.raises(KeyError):
        GuidelineStore.load("arr", tmp_path, emb).get("arr:NOPE")


def test_load_raises_missing(tmp_path):
    with pytest.raises(IndexMissingError, match=r"build_index\.py --venue arr"):
        GuidelineStore.load("arr", tmp_path, HashEmbedder())


def test_load_raises_stale_when_fingerprint_differs(tmp_path, chunks):
    emb = HashEmbedder()
    build_index("arr", chunks, emb, tmp_path)
    with pytest.raises(StaleIndexError, match=r"build_index\.py --venue arr"):
        GuidelineStore.load("arr", tmp_path, emb, expected_fingerprint="different")


def test_load_raises_stale_when_embedder_differs(tmp_path, chunks):
    build_index("arr", chunks, HashEmbedder(name="a"), tmp_path)
    with pytest.raises(StaleIndexError):
        GuidelineStore.load("arr", tmp_path, HashEmbedder(name="b"))


def test_store_supports_membership_by_chunk_id(hash_store):
    assert "arr:ARR-REPRO-01" in hash_store
    assert "arr:NOPE" not in hash_store
