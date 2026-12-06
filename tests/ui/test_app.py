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


def test_venue_picker_has_three_venues(ollama_up, indexes_ok):
    at = _run()
    assert at.segmented_control[0].options == ["IEEE", "ACM", "ARR"]
    assert at.segmented_control[0].value == "IEEE"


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
    assert list(df["Check"]) == [f"`{i.replace('-', '‑')}`"
                                 for i in ("ARR-STRUCT-01", "ARR-REPRO-02", "ARR-REPRO-03", "ARR-ETHICS-03")]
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


# --- C5 design -----------------------------------------------------------------------------------

def _md(at, where=None) -> list[str]:
    return [m.value for m in (where or at).markdown]


def test_compact_header_with_badges_for_the_selected_venue(ollama_up, indexes_ok):
    at = _run()
    assert [t.value for t in at.title] == ["Research paper reviewer"]
    md = _md(at, at.main)
    assert any("Local · llama3" in m for m in md) and any("RAG + LangGraph" in m for m in md)
    assert any("IEEE conference" in m for m in md)
    at.segmented_control[0].set_value("ARR").run()
    assert any("ACL Rolling Review" in m for m in _md(at, at.main))


def test_review_button_is_the_primary_action(ollama_up, indexes_ok):
    at = _run()
    assert at.button[0].label == "Review" and at.button[0].proto.type == "primary"


def test_empty_state_shows_how_it_works(ollama_up, indexes_ok):
    at = _run()
    assert [s.value for s in at.main.subheader] == ["How it works"]
    md = " ".join(_md(at, at.main))
    for step in ("Plan", "Retrieve", "Review", "Judge", "Score"):
        assert step in md


def test_results_replace_the_empty_state_and_show_a_chart(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# r", "file_name": "paper.pdf"})
    assert "How it works" not in [s.value for s in at.subheader]
    assert len(at.get("vega_lite_chart")) == 1
    assert len(at.progress) == len(at.metric) == 3  # one score bar per card


def test_unverified_and_na_are_listed_as_badges(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# r", "file_name": "paper.pdf"})
    md = _md(at, at.main)
    assert any(m.startswith("**Unverified:**") and "-badge[" in m for m in md)


def test_section_comments_have_kind_badges_quotes_and_citations(ollama_up, indexes_ok):
    at = _run(result={"report_json": sample_report(), "report_markdown": "# r", "file_name": "paper.pdf"})
    md = _md(at, at.main)
    assert any(m.startswith(":green-badge[:material/thumb_up: Strength]") for m in md)
    assert any(m.startswith("> ") for m in md)


def test_sidebar_shows_status_badges_including_reranker(ollama_up, indexes_ok):
    at = _run()
    md = _md(at, at.sidebar)
    assert any("Ollama · llama3" in m and "green-badge" in m for m in md)
    assert any("IEEE · 7 chunks" in m for m in md)
    assert any("Reranker on" in m for m in md)


def test_progress_status_stays_expanded_while_running(monkeypatch, ollama_up, indexes_ok):
    """Streamlit 1.67 collapses an st.status when update() omits `expanded`: every running update
    must pass expanded=True so the list of completed steps stays visible."""
    from streamlit.elements.lib.mutable_status_container import StatusContainer

    from src.graph import build

    calls = []
    real_update = StatusContainer.update
    monkeypatch.setattr(StatusContainer, "update",
                        lambda self, **kw: (calls.append(kw), real_update(self, **kw))[1])
    final = {"report_json": sample_report(), "report_markdown": "# r\n", "timings": []}
    monkeypatch.setattr(build, "build_graph", lambda deps: None)
    monkeypatch.setattr(build, "stream_review", lambda graph, path, venue: iter([
        {"type": "updates", "ns": (), "data": {"parse": {}}},
        {"type": "custom", "ns": (), "data": {"node": "review_section", "section": "Abstract",
                                              "status": "reviewing"}},
        {"type": "values", "ns": (), "data": final},
    ]))
    at = _run()
    at.file_uploader[0].set_value(("paper.md", b"# Title\n\nText.", "text/markdown")).run()
    at.button[0].click().run()
    assert not at.exception
    running = [c for c in calls if c.get("state") == "running"]
    assert running and all(c.get("expanded") is True for c in running)
    assert calls[-1]["state"] == "complete"


def test_overview_chart_is_static_with_full_category_labels(ollama_up, indexes_ok):
    """Scrolling the page over the chart must not zoom it (no scale-bound params), and long category
    names such as "Ethics & reproducibility" must not be cut off."""
    import json

    at = _run(result={"report_json": sample_report(), "report_markdown": "# r", "file_name": "paper.pdf"})
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    assert not any(p.get("bind") == "scales" for p in spec.get("params", []))
    y = spec["encoding"]["y"]
    assert y["field"] == "Category" and y["axis"]["labelLimit"] >= 200
    assert spec["encoding"]["x"]["axis"]["tickMinStep"] == 1


def test_score_card_headings_wrap_instead_of_truncating(ollama_up, indexes_ok):
    """st.metric labels are cut off with an ellipsis, so each card shows its heading as bold Markdown
    (which wraps) and keeps the metric label only for assistive technology."""
    at = _run(result={"report_json": sample_report(), "report_markdown": "# r", "file_name": "paper.pdf"})
    assert all(m.proto.label_visibility.value == m.proto.label_visibility.COLLAPSED for m in at.metric)
    md = [m.value for m in at.main.markdown]
    for label in ("Overall", "Structure", "Ethics & reproducibility"):
        assert f"**{label}**" in md


def test_headings_have_no_anchor_links(ollama_up, indexes_ok):
    for state in ({}, {"result": {"report_json": sample_report(), "report_markdown": "# r", "file_name": "p.pdf"}}):
        at = _run(**state)
        headings = list(at.title) + list(at.subheader) + list(at.header)
        assert headings and all(h.proto.hide_anchor for h in headings)
