"""Retrieval eval: hit rate@k and MRR over owner-verified queries with expected guideline chunk ids."""

import json
from pathlib import Path

import pytest
import yaml

from eval.retrieval.run_retrieval_eval import (
    NOTE,
    QuestionsFile,
    copied_runs,
    first_hit_rank,
    main,
    summarize,
)

REAL_QUESTIONS = Path("eval/retrieval/questions.yaml")


def test_first_hit_rank_is_one_based_and_none_when_missed():
    assert first_hit_rank(["a", "b", "c"], {"b"}) == 2
    assert first_hit_rank(["a", "b", "c"], {"c", "a"}) == 1
    assert first_hit_rank(["a", "b"], {"z"}) is None


def test_summarize_hit_rates_and_mrr():
    s = summarize([1, 3, None, 2], ks=(1, 3, 4))
    assert s == {"n": 4, "hit@1": 0.25, "hit@3": 0.75, "hit@4": 0.75, "mrr": round((1 + 1 / 3 + 0 + 1 / 2) / 4, 4)}


def test_summarize_empty_is_none():
    assert summarize([], ks=(1,)) == {"n": 0, "hit@1": None, "mrr": None}


def _file(**over):
    data = {"note": NOTE, "verified_by_owner": True, "queries": [
        {"id": "arr-q01", "venue": "arr", "kind": "question", "query": "Is a limitations section required?",
         "expected": ["arr:ARR-REPRO-01"]},
    ]}
    data.update(over)
    return data


def test_schema_rejects_duplicate_ids_and_empty_expected():
    q = _file()["queries"][0]
    with pytest.raises(ValueError, match="duplicate"):
        QuestionsFile.model_validate(_file(queries=[q, q]))
    with pytest.raises(ValueError):
        QuestionsFile.model_validate(_file(queries=[{**q, "expected": []}]))


def test_schema_requires_source_for_excerpts_and_the_exact_note():
    q = {**_file()["queries"][0], "kind": "excerpt"}
    with pytest.raises(ValueError, match="source"):
        QuestionsFile.model_validate(_file(queries=[q]))
    with pytest.raises(ValueError, match="note"):
        QuestionsFile.model_validate(_file(note="AI-drafted."))


def test_copied_runs_finds_three_word_runs_with_two_content_words():
    chunk = "Authors must describe the hyperparameters and how they were chosen."
    assert copied_runs("Do papers describe the hyperparameters used?", chunk) == ["describe the hyperparameters"]
    assert copied_runs("What is in the paper of the year?", "one of the best in the world") == []


class _Store:
    def __init__(self, ids):
        self.ids = ids
        self.manifest = {"fingerprint": "f" * 64, "embed_model": "hash-embedder", "count": len(ids)}

    def __contains__(self, chunk_id):
        return chunk_id in self.ids

    def search(self, query, k):
        from types import SimpleNamespace
        return [SimpleNamespace(chunk=SimpleNamespace(chunk_id=i), score=1.0) for i in self.ids[:k]]


def _write(tmp_path, data) -> Path:
    p = tmp_path / "questions.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


def test_refuses_unverified_questions(tmp_path, capsys):
    p = _write(tmp_path, _file(verified_by_owner=False))
    code = main(["--questions", str(p), "--out-dir", str(tmp_path)], store_for=lambda v: _Store([]))
    assert code == 2 and "not verified by the owner" in capsys.readouterr().err
    assert not list(tmp_path.glob("retrieval_*.json"))


def test_unknown_expected_id_is_an_error(tmp_path, capsys):
    p = _write(tmp_path, _file())
    code = main(["--questions", str(p), "--out-dir", str(tmp_path)], store_for=lambda v: _Store(["arr:OTHER"]))
    assert code == 2 and "arr:ARR-REPRO-01" in capsys.readouterr().err


def test_writes_results_and_never_overwrites(tmp_path):
    p = _write(tmp_path, _file())
    store = _Store(["arr:X", "arr:ARR-REPRO-01", "arr:Y", "arr:Z"])
    args = ["--questions", str(p), "--out-dir", str(tmp_path), "--label", "baseline"]
    assert main(args, store_for=lambda v: store) == 0
    assert main(args, store_for=lambda v: store) == 0
    files = sorted(tmp_path.glob("retrieval_*_baseline*.json"))
    assert len(files) == 2
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["overall"] == {"n": 1, "hit@1": 0.0, "hit@3": 1.0, "hit@4": 1.0, "mrr": 0.5}
    assert data["by_venue"]["arr"]["n"] == 1 and data["by_kind"]["question"]["n"] == 1
    assert data["queries"][0]["first_hit_rank"] == 2
    assert data["queries"][0]["retrieved"] == ["arr:X", "arr:ARR-REPRO-01", "arr:Y", "arr:Z"]
    assert data["note"] == NOTE and data["label"] == "baseline" and len(data["questions_sha256"]) == 64
    assert data["reranker"] is None


# --- the real, owner-verified file -------------------------------------------------------------------

def _real():
    if not REAL_QUESTIONS.exists():
        pytest.skip("questions.yaml not written yet")
    return QuestionsFile.model_validate(yaml.safe_load(REAL_QUESTIONS.read_text(encoding="utf-8")))


def test_real_questions_shape():
    qf = _real()
    assert len(qf.queries) == 30
    for venue in ("ieee", "acm", "arr"):
        assert sum(q.venue == venue for q in qf.queries) == 10
    assert 8 <= sum(q.kind == "excerpt" for q in qf.queries) <= 12


def test_real_expected_ids_exist_in_the_built_indexes():
    qf = _real()
    for venue in ("ieee", "acm", "arr"):
        chunks = Path(f"data/vector_store/{venue}/chunks.json")
        if not chunks.exists():
            pytest.skip(f"no {venue} index")
        ids = {c["chunk_id"] for c in json.loads(chunks.read_text(encoding="utf-8"))}
        missing = [e for q in qf.queries if q.venue == venue for e in q.expected if e not in ids]
        assert missing == []


def test_real_questions_do_not_copy_their_target_chunks():
    qf = _real()
    text = {}
    for venue in ("ieee", "acm", "arr"):
        chunks = Path(f"data/vector_store/{venue}/chunks.json")
        if chunks.exists():
            text.update({c["chunk_id"]: c["text"] for c in json.loads(chunks.read_text(encoding="utf-8"))})
    copied = {q.id: copied_runs(q.query, " ".join(text.get(e, "") for e in q.expected))
              for q in qf.queries if q.kind == "question"}
    assert {k: v for k, v in copied.items() if v} == {}


def test_results_record_reranker_and_search_time(tmp_path):
    p = _write(tmp_path, _file())
    store = _Store(["arr:ARR-REPRO-01"])
    store.reranker_name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert main(["--questions", str(p), "--out-dir", str(tmp_path), "--label", "rerank"],
                store_for=lambda v: store) == 0
    data = json.loads(next(tmp_path.glob("retrieval_*_rerank.json")).read_text(encoding="utf-8"))
    assert data["reranker"] == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert set(data["search_seconds"]) == {"mean", "max"}
    assert "search_seconds" in data["queries"][0]


def test_reranker_flag_builds_reranked_stores(monkeypatch, tmp_path):
    from eval.retrieval import run_retrieval_eval as rre

    asked = []
    monkeypatch.setattr(rre, "_default_store_for", lambda reranker=None: asked.append(reranker) or (lambda v: _Store(["arr:ARR-REPRO-01"])))
    p = _write(tmp_path, _file())
    assert main(["--questions", str(p), "--out-dir", str(tmp_path), "--reranker",
                 "cross-encoder/ms-marco-MiniLM-L6-v2"]) == 0
    assert asked == ["cross-encoder/ms-marco-MiniLM-L6-v2"]


def test_one_untimed_warm_up_search_per_venue(tmp_path):
    calls = []

    class CountingStore(_Store):
        def search(self, query, k):
            calls.append(query)
            return super().search(query, k)

    p = _write(tmp_path, _file())
    assert main(["--questions", str(p), "--out-dir", str(tmp_path)],
                store_for=lambda v: CountingStore(["arr:ARR-REPRO-01"])) == 0
    assert calls[0] == "warm-up" and len(calls) == 2
