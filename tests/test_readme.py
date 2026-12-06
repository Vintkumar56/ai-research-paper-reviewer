"""The README makes only claims the repository can back: generated graph, numbers read from results files."""

import json
import re
from pathlib import Path

import pytest
import yaml

README = Path("README.md")
MMD = Path("docs/graph.mmd")
RESULTS = Path("eval/results")


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    assert m, f"README has no '## {heading}' section"
    return m.group(1)


def _json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _flat(text: str) -> str:
    return " ".join(text.split())


# --- graph diagram ------------------------------------------------------------------------------

def test_graph_mmd_is_current():
    from scripts.export_mermaid import mermaid_text

    assert MMD.read_text(encoding="utf-8") == mermaid_text()


def test_readme_embeds_current_mermaid(readme):
    assert f"```mermaid\n{MMD.read_text(encoding='utf-8').rstrip()}\n```" in readme


def test_node_table_lists_every_graph_node(readme):
    from src.graph.build import NODE_NAMES

    how = _section(readme, "How it works")
    for node in NODE_NAMES:
        assert f"| `{node}` |" in how
    assert "rule-based planner" in how


# --- evaluation numbers come from results files -------------------------------------------------

def _paper_eval_files() -> list[Path]:
    return sorted(p for p in RESULTS.glob("*.json") if "n_papers" in json.loads(p.read_text(encoding="utf-8")))


def test_readme_eval_section_backed_by_results(readme):
    ev = _section(readme, "Evaluation")
    files = _paper_eval_files()
    if not files:
        assert "Not yet measured" in ev
        return
    newest = files[-1]
    assert newest.as_posix() in ev
    assert f"n = {json.loads(newest.read_text(encoding='utf-8'))['n_papers']} papers" in ev


@pytest.mark.parametrize("name", [
    "2026-12-05T1129_llama3.json", "2026-12-05T1129_llama3_rematch.json", "2026-12-05T1311_llama3.json",
    "2026-12-05T1630_qwen2.5-7b.json", "2026-12-05T2000_llama3.json",
])
def test_paper_eval_rows_match_their_results_files(readme, name):
    t = _json(name)["totals"]
    rows = [line for line in _section(readme, "Evaluation").splitlines()
            if line.startswith("|") and f"eval/results/{name}`" in line]
    assert len(rows) == 1, name
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    assert [str(t["found"]), str(t["missed"]), str(t["extra"])] == cells[4:7]


def test_expected_issues_note_is_verbatim(readme):
    assert '"AI-assisted drafting of expected issues, each verified by me against the paper."' in readme
    assert "2023.acl-short.1" in _section(readme, "Evaluation")


def test_retrieval_numbers_match_results_files(readme):
    ev = _flat(_section(readme, "Evaluation"))
    before, after = _json("retrieval_2026-12-05T1940_no-reranker.json"), _json("retrieval_2026-12-05T1941_reranker.json")
    for group in ("overall", "question", "excerpt"):
        b = before["overall"] if group == "overall" else before["by_kind"][group]
        a = after["overall"] if group == "overall" else after["by_kind"][group]
        for key in ("hit@1", "hit@3", "hit@4", "mrr"):
            assert f"{b[key]:.3f} → {a[key]:.3f}" in ev, (group, key)
    from eval.retrieval.run_retrieval_eval import NOTE

    assert NOTE in ev


def test_faithfulness_counts_match_and_owner_wording(readme):
    ev = _section(readme, "Evaluation")
    counts = _json("faithfulness_2026-12-05T1956.json")["by_model"]
    for model, c in counts.items():
        assert f"| {model} | {c['n']} | {c['supports']} | {c['partly']} | {c['does_not_support']} |" in ev
    assert ("first-pass labels were suggested by Claude in the chat app, blind to the model, "
            "and I reviewed each one") in _flat(ev)


# --- performance --------------------------------------------------------------------------------

def test_performance_uses_only_clean_runs(readme):
    perf = _flat(_section(readme, "Performance"))
    assert "i7-12700H" in perf and "RTX 3050" in perf
    assert "2026-12-05T1311_llama3" in perf and "acl2023-short-110" in perf
    assert "not representative" in perf
    reports = Path("eval/results/2026-12-05T2000_llama3_reports")
    for paper in ("acl2023-short-1", "acl2023-short-20", "acl2023-short-60"):
        steps = sum(t["seconds"] for t in
                    json.loads((reports / f"{paper}.pdf.json").read_text(encoding="utf-8"))["timings"])
        assert f"{steps:.1f}" not in perf, paper


# --- honesty ------------------------------------------------------------------------------------

def test_readme_has_no_banned_claims(readme):
    for banned in ("GPT", "OpenAI", "API key", "state-of-the-art", "accurate"):
        assert banned.lower() not in readme.lower(), banned


def test_readme_states_quote_limitation(readme):
    assert "checks that a quote exists in the paper, not that it supports the verdict" in _flat(
        _section(readme, "Limitations"))


def test_readme_states_arr_checklist_limitation(readme):
    assert ("The ARR corpus copy of the Responsible NLP checklist omits the guidance text under D1–D5 (only the "
            "questions were saved), so annotator-related retrieval has a single matching chunk (affects arr-q07)."
            ) in _flat(_section(readme, "Limitations"))


def test_readme_states_arr_anonymity_note(readme):
    note = yaml.safe_load(Path("data/guidelines/checklists/arr.yaml").read_text(encoding="utf-8"))["drafted_note"]
    assert "ARR checks assume an anonymized review version; camera-ready papers will fail anonymity checks by design." in note
    assert "ARR checks assume an anonymized review version; camera-ready papers will fail anonymity checks by design." in _flat(readme)


def test_readme_says_judge_never_changes_score(readme):
    assert "never changes the score" in _flat(_section(readme, "How it works"))


def test_readme_states_ai_assisted_development(readme):
    assert ("Built with AI-assisted development (Claude Code); design decisions, checklist review and "
            "evaluation are by the author.") in _flat(readme)


def test_readme_names_no_removed_components(readme):
    for gone in ("CrewAI", "streamlit_app.py", "pdfplumber", "SIMPLIFICATION_SUMMARY"):
        assert gone not in readme, gone
