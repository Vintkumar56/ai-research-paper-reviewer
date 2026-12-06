"""Task C2: the single Streamlit app, run headless with AppTest (no Ollama, no index)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.llm import client
from src.llm.client import OllamaUnavailableError
from src.rag import store
from src.rag.store import IndexMissingError
from tests.ui.report_fixture import sample_report

APP = str(Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py")


class _Store:
    manifest = {"count": 7}


@pytest.fixture
def ollama_up(monkeypatch):
    monkeypatch.setattr(client, "check_ollama", lambda settings: None)


@pytest.fixture
def indexes_ok(monkeypatch):
    monkeypatch.setattr(store.GuidelineStore, "load", classmethod(lambda cls, *a, **k: _Store()))


def _run(**state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def _sidebar_text(at: AppTest) -> str:
    parts = [e.value for e in at.sidebar.markdown] + [e.value for e in at.sidebar.error]
    parts += [e.value for e in at.sidebar.success] + [e.value for e in at.sidebar.warning]
    parts += [e.value for e in at.sidebar.caption]
    return "\n".join(parts)


def _checks_table(at: AppTest):
    tables = [t.value for t in at.table if "Verdict" in t.value.columns]
    assert len(tables) == 1
    return tables[0]


def test_app_renders_without_exception(ollama_up, indexes_ok):
    at = _run()
    assert not at.exception


def test_venue_selector_has_three_venues(ollama_up, indexes_ok):
    at = _run()
    assert at.selectbox[0].options == ["IEEE", "ACM", "ARR"]


def test_sidebar_shows_ollama_down_message(monkeypatch, indexes_ok):
    def down(settings):
        raise OllamaUnavailableError("Ollama is not running at http://localhost:11434. Start it with: ollama serve")

    monkeypatch.setattr(client, "check_ollama", down)
    at = _run()
    assert not at.exception
    assert "ollama serve" in _sidebar_text(at)


def test_sidebar_shows_rebuild_hint_for_missing_index(monkeypatch, ollama_up):
    def load(cls, venue, *a, **k):
        if venue == "arr":
            raise IndexMissingError("No guideline index for 'arr'. Run: python scripts\\build_index.py --venue arr")
        return _Store()

    monkeypatch.setattr(store.GuidelineStore, "load", classmethod(load))
    at = _run()
    assert not at.exception
    assert "build_index.py --venue arr" in _sidebar_text(at)


def test_review_button_disabled_without_upload(ollama_up, indexes_ok):
    at = _run()
    assert at.button[0].label == "Review"
    assert at.button[0].disabled


def test_results_render_in_four_tabs(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# Review report: paper.pdf\n",
                      "file_name": "paper.pdf"})
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Summary", "Checks", "Section comments", "Downloads"]
    metrics = at.metric
    assert [m.label for m in metrics] == ["Overall", "Structure", "Ethics & reproducibility"]
    assert metrics[0].value == "74.2"
    assert metrics[0].delta == "12/16 passed"
    df = _checks_table(at)
    assert list(df["Check"]) == ["`ARR-STRUCT-01`", "`ARR-REPRO-02`", "`ARR-REPRO-03`", "`ARR-ETHICS-03`"]
    assert "“We use the A3DS dataset.” (2 Methods)" in list(df["Evidence"])
    assert "ARR · Responsible NLP Research checklist § B2. Licences and terms of use" in list(df["Guideline"])
    assert [e.label for e in at.expander] == ["Abstract · 1 comment",
                                              "2 Methods (part 1/2) · 1 comment · 1 rejected · 1 LLM error"]
    assert len(at.get("download_button")) == 2


def test_headings_have_no_emoji(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# r\n", "file_name": "paper.pdf"})
    headings = [e.value for e in at.title] + [e.value for e in at.header] + [e.value for e in at.subheader]
    headings += [t.label for t in at.tabs] + [e.label for e in at.expander]
    assert headings
    assert all(ord(ch) < 0x2190 for h in headings for ch in h), headings


def test_summary_shows_judge_flags_and_review_plan(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# Review report: paper.pdf\n",
                      "file_name": "paper.pdf"})
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("pass in 2 Methods (part 1/2) but fail in Abstract" in w for w in warnings)
    plan = at.table[0].value
    assert list(plan["Section"]) == ["Abstract", "2 Methods (part 1/2)"]
    assert list(plan["Checks"]) == ["(review only)", "ARR-REPRO-02, ARR-REPRO-03"]
