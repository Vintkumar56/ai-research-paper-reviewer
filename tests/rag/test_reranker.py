"""Cross-encoder reranking of FAISS candidates (no model download in tests)."""

import pytest

from src.rag.corpus import GuidelineChunk
from src.rag.reranker import CrossEncoderReranker
from src.rag.store import GuidelineStore, build_index
from tests.fakes import HashEmbedder

TEXTS = [
    "Report the random seeds and the number of runs.",
    "The abstract must not exceed two hundred words.",
    "Name the licence of every dataset you release.",
    "Figures must be readable in greyscale.",
    "State how annotators were recruited and paid.",
]


class KeywordReranker:
    """Scores a passage by whether it contains `wanted`; records what it was asked to score."""
    name = "keyword-reranker"

    def __init__(self, wanted: str):
        self.wanted, self.seen = wanted, []

    def score(self, query, texts):
        self.seen.append(list(texts))
        return [1.0 if self.wanted in t else 0.0 for t in texts]


@pytest.fixture
def store(tmp_path):
    chunks = [GuidelineChunk(chunk_id=f"t:c{i}", venue="t", kind="checklist", source_file="t.yaml", section="s",
                             text=t) for i, t in enumerate(TEXTS)]
    emb = HashEmbedder()
    build_index("t", chunks, emb, tmp_path)
    return lambda **kw: GuidelineStore.load("t", tmp_path, emb, **kw)


def test_without_reranker_search_is_unchanged(store):
    plain = store()
    assert plain.reranker_name is None
    assert [p.chunk.chunk_id for p in plain.search("random seeds runs", 2)][0] == "t:c0"


def test_reranker_reorders_faiss_candidates_and_returns_k(store):
    rr = KeywordReranker("annotators")
    s = store(reranker=rr, rerank_candidates=5)
    out = s.search("random seeds runs", 2)
    assert [p.chunk.chunk_id for p in out][0] == "t:c4"  # FAISS ranks it low; the reranker puts it first
    assert len(out) == 2 and out[0].score == 1.0
    assert len(rr.seen[0]) == 5
    assert s.reranker_name == "keyword-reranker"


def test_reranker_sees_at_most_rerank_candidates(store):
    rr = KeywordReranker("x")
    store(reranker=rr, rerank_candidates=3).search("anything", 2)
    assert len(rr.seen[0]) == 3


def test_reranker_gets_at_least_k_candidates(store):
    rr = KeywordReranker("x")
    store(reranker=rr, rerank_candidates=1).search("anything", 4)
    assert len(rr.seen[0]) == 4


def test_cross_encoder_loads_lazily_on_cpu(monkeypatch):
    import sys
    import types

    made = []

    class FakeCE:
        def __init__(self, name, device=None):
            made.append((name, device))

        def predict(self, pairs, convert_to_numpy=True):
            return [float(len(t)) for _, t in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCE))
    rr = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")
    assert made == []
    assert rr.score("q", ["ab", "abcd"]) == [2.0, 4.0]
    assert made == [("cross-encoder/ms-marco-MiniLM-L6-v2", "cpu")]
    assert rr.name == "cross-encoder/ms-marco-MiniLM-L6-v2"
