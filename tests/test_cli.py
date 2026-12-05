import json
from dataclasses import replace

import pytest

import src.cli as cli
from src.llm.client import OllamaUnavailableError
from src.rag.store import StaleIndexError
from tests.fakes import RuleBasedLLM
from tests.graph.test_build import PAPER_MD


@pytest.fixture
def paper(tmp_path):
    p = tmp_path / "my paper.md"
    p.write_text(PAPER_MD, encoding="utf-8")
    return p


@pytest.fixture
def fake_env(monkeypatch, make_deps):
    deps = replace(make_deps([]), llm=RuleBasedLLM())
    monkeypatch.setattr(cli, "default_deps", lambda settings: deps)
    monkeypatch.setattr(cli, "check_ollama", lambda settings: None)
    return deps


def test_cli_review_writes_outputs(fake_env, paper, tmp_path, capsys):
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    code = cli.main(["review", str(paper), "--venue", "arr", "--out-md", str(md), "--out-json", str(js)])
    out = capsys.readouterr().out
    assert code == 0
    assert md.read_text(encoding="utf-8").startswith("# Review report")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert "review_section" in out and "Overall" in out
    assert "wall clock" in out and "lock wait" in out
    assert set(data["run"]) >= {"wall_seconds", "steps_seconds", "overhead_seconds", "lock_wait_seconds", "retrieval_seconds", "llm_calls"}


def test_cli_exit_code_when_ollama_down(fake_env, paper, monkeypatch, capsys):
    def down(settings):
        raise OllamaUnavailableError("Ollama is not running at http://localhost:11434. Start it with: ollama serve")

    monkeypatch.setattr(cli, "check_ollama", down)
    assert cli.main(["review", str(paper), "--venue", "arr"]) == 3
    err = capsys.readouterr().err
    assert "ollama serve" in err and "Traceback" not in err


def test_cli_exit_code_stale_index(fake_env, paper, monkeypatch, capsys):
    def stale(venue):
        raise StaleIndexError("Guideline index for 'arr' is out of date. Run: python scripts\\build_index.py --venue arr")

    monkeypatch.setattr(fake_env, "store_for", stale)
    assert cli.main(["review", str(paper), "--venue", "arr"]) == 4
    assert "build_index.py" in capsys.readouterr().err


def test_cli_exit_code_no_text(fake_env, tmp_path, capsys):
    empty = tmp_path / "scan.txt"
    empty.write_text("tiny", encoding="utf-8")
    assert cli.main(["review", str(empty), "--venue", "arr"]) == 2
    assert "OCR" in capsys.readouterr().err


def test_cli_missing_file(fake_env, tmp_path, capsys):
    assert cli.main(["review", str(tmp_path / "nope.pdf"), "--venue", "arr"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_rejects_unknown_venue(fake_env, paper):
    with pytest.raises(SystemExit) as exc:
        cli.main(["review", str(paper), "--venue", "neurips"])
    assert exc.value.code == 2


def test_default_deps_builds_fallback_model_only_when_set():
    from dataclasses import replace

    from src.cli import default_deps
    from src.config import Settings

    assert default_deps(Settings()).fallback_llm is None
    deps = default_deps(replace(Settings(), fallback_model="qwen2.5:7b"))
    assert deps.fallback_llm.model == "qwen2.5:7b"
    assert deps.max_attempts == Settings().llm_attempts + 1


def test_doctor_checks_fallback_model_when_set(monkeypatch, capsys):
    from dataclasses import replace
    from types import SimpleNamespace

    from src import cli
    from src.config import Settings
    from src.llm.client import OllamaUnavailableError

    def fake_check(settings):
        if settings.model == "qwen2.5:7b":
            raise OllamaUnavailableError("Model 'qwen2.5:7b' not found in Ollama. Run: ollama pull qwen2.5:7b")

    store = SimpleNamespace(manifest={"count": 1, "built_at": "now"})
    monkeypatch.setattr(cli, "check_ollama", fake_check)
    monkeypatch.setattr(cli, "default_deps", lambda s: SimpleNamespace(store_for=lambda v: store))
    code = cli._doctor(replace(Settings(), fallback_model="qwen2.5:7b"))
    out = capsys.readouterr().out
    assert code == 1
    assert "[FAIL] fallback model: Model 'qwen2.5:7b' not found" in out


def test_default_deps_passes_reranker_to_the_store_only_when_set(monkeypatch):
    from dataclasses import replace

    from src import cli
    from src.config import Settings

    seen = []
    monkeypatch.setattr(cli.GuidelineStore, "load", classmethod(lambda c, *a, **kw: seen.append(kw) or "store"))
    monkeypatch.setattr(cli, "load_corpus", lambda venue, settings: [])
    cli.default_deps(replace(Settings(), reranker_model=None)).store_for("arr")
    cli.default_deps(Settings()).store_for("arr")
    assert seen[0]["reranker"] is None
    assert seen[1]["reranker"].name == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert seen[1]["rerank_candidates"] == 20


@pytest.mark.parametrize("model, expected", [
    ("cross-encoder/ms-marco-MiniLM-L6-v2",
     "[info] reranker: cross-encoder/ms-marco-MiniLM-L6-v2 on CPU over the top 20 FAISS candidates "
     "(turn off with REVIEWER_RERANKER_MODEL=none)"),
    (None, "[info] reranker: off (FAISS ranking only); unset REVIEWER_RERANKER_MODEL to turn it on"),
])
def test_doctor_shows_reranker(monkeypatch, capsys, model, expected):
    from dataclasses import replace
    from types import SimpleNamespace

    from src import cli
    from src.config import Settings

    store = SimpleNamespace(manifest={"count": 1, "built_at": "now"})
    monkeypatch.setattr(cli, "check_ollama", lambda s: None)
    monkeypatch.setattr(cli, "default_deps", lambda s: SimpleNamespace(store_for=lambda v: store))
    cli._doctor(replace(Settings(), reranker_model=model))
    assert expected in capsys.readouterr().out
