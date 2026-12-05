"""Citation faithfulness: owner labels whether each cited guideline passage supports the review comment."""

import json
from pathlib import Path

import pytest
import yaml

from eval.retrieval.sample_citations import (
    LABELS,
    FaithfulnessFile,
    collect,
    main,
    sample_pairs,
    summarize,
)

REAL = Path("eval/retrieval/faithfulness.yaml")
REAL_SOURCES = Path("eval/retrieval/faithfulness_sources.json")


def _report(model, comments, file="paper.pdf"):
    return {"model": model, "file": file, "venue": "arr", "sections": [
        {"label": "2 Methods", "comments": comments}]}


def _comment(text, chunk="arr:c#1", kind="weakness", quote="q"):
    return {"kind": kind, "text": text, "paper_quote": quote, "guideline_chunk_id": chunk, "citation": f"src § {chunk}"}


def _write_reports(folder: Path, model: str, n: int) -> Path:
    folder.mkdir(parents=True)
    comments = [_comment(f"{model} comment {i}") for i in range(n)] + [_comment("no citation", chunk=None)]
    (folder / "paper.pdf.json").write_text(json.dumps(_report(model, comments)), encoding="utf-8")
    return folder


CHUNKS = {"arr:c#1": "The guideline passage text."}


def test_collect_keeps_only_comments_that_cite_a_passage(tmp_path):
    pairs = collect(_write_reports(tmp_path / "r", "llama3", 3), CHUNKS)
    assert len(pairs) == 3
    p = pairs[0]
    assert p["model"] == "llama3" and p["section"] == "2 Methods" and p["passage"] == "The guideline passage text."
    assert p["comment"] == "llama3 comment 0" and p["cited_chunk"] == "arr:c#1"


def test_sample_takes_every_primary_pair_and_a_seeded_share_of_the_other(tmp_path):
    primary = collect(_write_reports(tmp_path / "a", "llama3", 19), CHUNKS)
    other = collect(_write_reports(tmp_path / "b", "qwen2.5:7b", 50), CHUNKS)
    one = sample_pairs(primary, other, n_other=11, seed=7)
    two = sample_pairs(primary, other, n_other=11, seed=7)
    assert one == two
    assert len(one) == 30 and [p["id"] for p in one] == [f"p{i:02d}" for i in range(1, 31)]
    assert sum(p["model"] == "llama3" for p in one) == 19
    assert {p["comment"] for p in primary} <= {p["comment"] for p in one}


def test_main_writes_blind_label_file_and_separate_sources(tmp_path):
    a, b = _write_reports(tmp_path / "a", "llama3", 4), _write_reports(tmp_path / "b", "qwen2.5:7b", 6)
    chunks = tmp_path / "chunks.json"
    chunks.write_text(json.dumps([{"chunk_id": "arr:c#1", "text": "The guideline passage text."}]), encoding="utf-8")
    out, src = tmp_path / "faith.yaml", tmp_path / "sources.json"
    args = ["--primary", str(a), "--other", str(b), "--n-other", "2", "--chunks", str(chunks),
            "--out", str(out), "--sources", str(src)]
    assert main(args) == 0
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["labelled_by_owner"] is False and len(data["pairs"]) == 6
    assert all(p["label"] is None and "model" not in p for p in data["pairs"])
    sources = json.loads(src.read_text(encoding="utf-8"))
    assert set(sources["pairs"]) == {p["id"] for p in data["pairs"]}
    assert sources["seed"] and sources["primary"] == a.as_posix()


def test_main_never_overwrites_an_existing_label_file(tmp_path, capsys):
    out = tmp_path / "faith.yaml"
    out.write_text("labels: mine", encoding="utf-8")
    code = main(["--primary", str(tmp_path), "--other", str(tmp_path), "--out", str(out),
                 "--sources", str(tmp_path / "s.json")])
    assert code == 2 and "exists" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "labels: mine"


def _labelled(labels, done=True):
    return FaithfulnessFile.model_validate({
        "note": "x", "labelled_by_owner": done,
        "pairs": [{"id": f"p{i:02d}", "section": "s", "comment_kind": "weakness", "comment": "c", "paper_quote": "q",
                   "cited_chunk": "arr:c#1", "citation": "src", "passage": "p", "label": lab}
                  for i, lab in enumerate(labels, start=1)]})


def test_summarize_counts_labels_per_model():
    f = _labelled(["supports", "partly", "does_not_support", "supports"])
    models = {"p01": "llama3", "p02": "llama3", "p03": "qwen2.5:7b", "p04": "qwen2.5:7b"}
    s = summarize(f, models)
    assert s["llama3"] == {"n": 2, "supports": 1, "partly": 1, "does_not_support": 0}
    assert s["qwen2.5:7b"] == {"n": 2, "supports": 1, "partly": 0, "does_not_support": 1}
    assert "all" not in s  # never pooled across models
    assert set(LABELS) == {"supports", "partly", "does_not_support"}


def test_summarize_refuses_unlabelled_pairs_or_unfinished_file():
    with pytest.raises(ValueError, match="p02"):
        summarize(_labelled(["supports", None]), {"p01": "llama3", "p02": "llama3"})
    with pytest.raises(ValueError, match="labelled_by_owner"):
        summarize(_labelled(["supports"], done=False), {"p01": "llama3"})


# --- the real file -------------------------------------------------------------------------------

def test_real_file_has_30_blind_pairs_matching_the_sources():
    if not REAL.exists():
        pytest.skip("faithfulness.yaml not written yet")
    f = FaithfulnessFile.model_validate(yaml.safe_load(REAL.read_text(encoding="utf-8")))
    sources = json.loads(REAL_SOURCES.read_text(encoding="utf-8"))
    assert len(f.pairs) == 30
    assert {p.id for p in f.pairs} == set(sources["pairs"])
    models = [sources["pairs"][p.id]["model"] for p in f.pairs]
    assert models.count("llama3") == 19 and models.count("qwen2.5:7b") == 11
