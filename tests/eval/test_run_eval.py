"""Eval runner with a fake review_fn. All papers and expectations are synthetic tmp_path files."""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eval import run_eval
from eval.run_eval import main
from src.llm.client import OllamaUnavailableError

EXPECTED_ONE = """\
papers:
  - file: synthetic.txt
    venue: arr
    expected_issues:
      - id: e1
        check_id: X-01
      - id: e2
        section: methods
        keywords: [threshold]
      - id: e3
        check_id: X-07
"""

FAKE_REPORT = {
    "checks": [
        {"check_id": "X-01", "verdict": "fail", "evidence_section": None, "rationale": "synthetic"},
        {"check_id": "X-02", "verdict": "fail", "evidence_section": None, "rationale": "synthetic"},
        {"check_id": "X-03", "verdict": "pass", "evidence_section": None, "rationale": "synthetic"},
    ],
    "sections": [{"name": "methods", "label": "2 Method", "errors": [], "comments": [
        {"kind": "weakness", "text": "The threshold is not justified."}]}],
}


@pytest.fixture
def layout(tmp_path):
    papers = tmp_path / "papers"
    papers.mkdir()
    out = tmp_path / "results"
    expected = tmp_path / "expected_issues.yaml"
    return tmp_path, papers, out, expected


def _args(expected, papers, out):
    return ["--expected", str(expected), "--papers-dir", str(papers), "--out-dir", str(out)]


def _never_called(file, venue):
    raise AssertionError("review_fn must not be called")


def test_refuses_empty_expected_file(layout, capsys):
    _, papers, out, expected = layout
    expected.write_text("# Written by hand by the repository owner.\npapers: []\n", encoding="utf-8")
    assert main(_args(expected, papers, out), review_fn=_never_called) == 2
    assert "has no papers yet" in capsys.readouterr().err
    assert not out.exists() or not any(out.iterdir())


def test_missing_paper_file_exit_2(layout, capsys):
    _, papers, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    assert main(_args(expected, papers, out), review_fn=_never_called) == 2
    assert "synthetic.txt" in capsys.readouterr().err
    assert not out.exists() or not any(out.iterdir())


def test_invalid_expected_entry_exit_2(layout, capsys):
    _, papers, out, expected = layout
    expected.write_text("papers:\n  - file: a.txt\n    venue: arr\n    expected_issues:\n      - id: e1\n",
                        encoding="utf-8")
    assert main(_args(expected, papers, out), review_fn=_never_called) == 2
    assert "e1" in capsys.readouterr().err


def test_writes_results_json_with_n_papers(layout, capsys, monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3.1:8b")
    _, papers, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    (papers / "synthetic.txt").write_text("synthetic paper", encoding="utf-8")
    calls = []

    def fake_review(file, venue):
        calls.append((file, venue))
        return FAKE_REPORT

    assert main(_args(expected, papers, out), review_fn=fake_review) == 0
    assert calls == [(str(papers / "synthetic.txt"), "arr")]
    files = list(out.glob("*.json"))
    assert len(files) == 1
    assert files[0].name.endswith("_llama3.1-8b.json")  # ':' is not allowed in Windows file names
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert {"date", "git_commit", "model", "settings", "n_papers", "papers", "totals"} <= data.keys()
    assert data["model"] == "llama3.1:8b"
    assert data["n_papers"] == 1
    paper = data["papers"][0]
    assert paper["found"] == ["e1", "e2"] and paper["missed"] == ["e3"]
    assert [x["ref"] for x in paper["extra"]] == ["X-02"]
    t = data["totals"]
    assert t == {"expected": 3, "found": 2, "missed": 1, "extra": 1}
    assert t["found"] + t["missed"] == t["expected"]
    printed = capsys.readouterr().out
    assert "synthetic.txt" in printed and "expected" in printed


def _one_paper(layout):
    _, papers, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    (papers / "synthetic.txt").write_text("synthetic paper", encoding="utf-8")
    return papers, out, expected


def test_results_file_name_has_date_and_time(layout, monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3")
    monkeypatch.setattr(run_eval, "_now", lambda: dt.datetime(2026, 11, 29, 18, 30, 12))
    papers, out, expected = _one_paper(layout)
    assert main(_args(expected, papers, out), review_fn=lambda f, v: FAKE_REPORT) == 0
    assert [p.name for p in out.glob("*.json")] == ["2026-11-29T1830_llama3.json"]
    data = json.loads((out / "2026-11-29T1830_llama3.json").read_text(encoding="utf-8"))
    assert data["date"] == "2026-11-29"
    assert data["started_at"] == "2026-11-29T18:30:12"


def test_runs_at_different_times_keep_both_files(layout, monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3")
    papers, out, expected = _one_paper(layout)
    for minute in (30, 45):
        monkeypatch.setattr(run_eval, "_now", lambda m=minute: dt.datetime(2026, 11, 29, 18, m))
        assert main(_args(expected, papers, out), review_fn=lambda f, v: FAKE_REPORT) == 0
    assert sorted(p.name for p in out.glob("*.json")) == ["2026-11-29T1830_llama3.json",
                                                         "2026-11-29T1845_llama3.json"]


def test_runs_in_the_same_minute_never_overwrite(layout, monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3")
    monkeypatch.setattr(run_eval, "_now", lambda: dt.datetime(2026, 11, 29, 18, 30))
    papers, out, expected = _one_paper(layout)
    for _ in range(3):
        assert main(_args(expected, papers, out), review_fn=lambda f, v: FAKE_REPORT) == 0
    assert sorted(p.name for p in out.glob("*.json")) == ["2026-11-29T1830_llama3.json",
                                                         "2026-11-29T1830_llama3_2.json",
                                                         "2026-11-29T1830_llama3_3.json"]


def test_runs_as_module_from_repo_root(layout):
    _, papers, out, expected = layout
    expected.write_text("papers: []\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "eval.run_eval", *_args(expected, papers, out)],
                          capture_output=True, text=True)
    assert proc.returncode == 2, proc.stderr
    assert "has no papers yet" in proc.stderr


def test_does_not_modify_sys_path():
    source = Path("eval/run_eval.py").read_text(encoding="utf-8")
    assert "sys.path" not in source


def test_ollama_down_exit_3(layout, capsys):
    _, papers, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    (papers / "synthetic.txt").write_text("synthetic paper", encoding="utf-8")

    def down(file, venue):
        raise OllamaUnavailableError("Ollama is not running at http://localhost:11434. Start it with: ollama serve")

    assert main(_args(expected, papers, out), review_fn=down) == 3
    assert "ollama serve" in capsys.readouterr().err
    assert not out.exists() or not any(out.iterdir())


# ---------- diagnostics: saved reports, expected checks' verdicts, --rematch ----------

def _run_once(layout, monkeypatch, report=None):
    monkeypatch.setenv("REVIEWER_MODEL", "llama3")
    monkeypatch.setattr(run_eval, "_now", lambda: dt.datetime(2026, 12, 5, 11, 29))
    papers, out, expected = _one_paper(layout)
    assert main(_args(expected, papers, out), review_fn=lambda f, v: report or FAKE_REPORT) == 0
    return papers, out, expected, out / "2026-12-05T1129_llama3.json"


def test_saves_full_report_per_paper_next_to_results(layout, monkeypatch):
    _, out, _, results = _run_once(layout, monkeypatch)
    paper = json.loads(results.read_text(encoding="utf-8"))["papers"][0]
    assert paper["report_file"] == "2026-12-05T1129_llama3_reports/synthetic.txt.json"
    saved = json.loads((out / paper["report_file"]).read_text(encoding="utf-8"))
    assert saved == FAKE_REPORT


def test_lists_actual_verdict_of_each_expected_check(layout, monkeypatch):
    report = {**FAKE_REPORT, "checks": [
        {"check_id": "X-01", "verdict": "unverified", "evidence_section": None,
         "rationale": "LLM output invalid for: 2 Method (no quote)"},
    ]}
    _, _, _, results = _run_once(layout, monkeypatch, report)
    paper = json.loads(results.read_text(encoding="utf-8"))["papers"][0]
    assert paper["check_verdicts"] == [
        {"issue_id": "e1", "check_id": "X-01", "verdict": "unverified",
         "rationale": "LLM output invalid for: 2 Method (no quote)", "evidence_section": None},
        {"issue_id": "e3", "check_id": "X-07", "verdict": "missing",
         "rationale": "check not in the report", "evidence_section": None},
    ]


def test_rematch_uses_saved_reports_and_never_reviews(layout, monkeypatch, capsys):
    papers, out, expected, results = _run_once(layout, monkeypatch)
    before = results.read_text(encoding="utf-8")
    assert main(["--rematch", str(results), "--expected", str(expected)], review_fn=_never_called) == 0
    assert results.read_text(encoding="utf-8") == before  # the original is never overwritten
    rematched = out / "2026-12-05T1129_llama3_rematch.json"
    data = json.loads(rematched.read_text(encoding="utf-8"))
    assert data["rematch_of"] == "2026-12-05T1129_llama3.json"
    assert data["source"] == "saved reports"
    assert data["papers"][0]["found"] == ["e1", "e2"]
    assert data["papers"][0]["check_verdicts"][0]["verdict"] == "fail"
    assert data["totals"] == {"expected": 3, "found": 2, "missed": 1, "extra": 1}
    printed = capsys.readouterr().out
    assert "synthetic.txt" in printed and "Wrote" in printed


def test_rematch_twice_keeps_both_files(layout, monkeypatch):
    _, out, expected, results = _run_once(layout, monkeypatch)
    for _ in range(2):
        assert main(["--rematch", str(results), "--expected", str(expected)], review_fn=_never_called) == 0
    assert sorted(p.name for p in out.glob("*_rematch*.json")) == [
        "2026-12-05T1129_llama3_rematch.json", "2026-12-05T1129_llama3_rematch_2.json"]


def test_rematch_results_without_saved_reports(layout):
    """Results written before reports were saved: raised issues are rebuilt from `extra` plus the
    found check_id issues (whose failed check matched); keyword issues found then stay found."""
    _, papers, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    out.mkdir()
    legacy = out / "2026-12-05T1129_llama3.json"
    legacy.write_text(json.dumps({
        "model": "llama3", "git_commit": "afe48d9", "n_papers": 1,
        "papers": [{"file": "synthetic.txt", "found": ["e1", "e2"], "missed": ["e3"],
                    "extra": [{"kind": "check", "ref": "X-02", "section": None, "text": "synthetic"}]}],
        "totals": {"expected": 3, "found": 2, "missed": 1, "extra": 1},
    }), encoding="utf-8")
    assert main(["--rematch", str(legacy), "--expected", str(expected)], review_fn=_never_called) == 0
    data = json.loads((out / "2026-12-05T1129_llama3_rematch.json").read_text(encoding="utf-8"))
    assert data["source"].startswith("results only")
    p = data["papers"][0]
    assert p["found"] == ["e1", "e2"] and p["missed"] == ["e3"]
    assert [x["ref"] for x in p["extra"]] == ["X-02"]
    assert {c["check_id"]: c["verdict"] for c in p["check_verdicts"]} == {"X-01": "fail", "X-07": "not saved"}


def test_rematch_missing_results_file_exit_2(layout, capsys):
    _, _, out, expected = layout
    expected.write_text(EXPECTED_ONE, encoding="utf-8")
    assert main(["--rematch", str(out / "nope.json"), "--expected", str(expected)], review_fn=_never_called) == 2
    assert "nope.json" in capsys.readouterr().err


def test_rematch_paper_not_in_results_exit_2(layout, monkeypatch, capsys):
    _, _, expected, results = _run_once(layout, monkeypatch)
    expected.write_text(EXPECTED_ONE.replace("synthetic.txt", "other.txt"), encoding="utf-8")
    assert main(["--rematch", str(results), "--expected", str(expected)], review_fn=_never_called) == 2
    assert "other.txt" in capsys.readouterr().err


def test_results_and_rematch_name_the_matching_mode(layout, monkeypatch, capsys):
    _, out, expected, results = _run_once(layout, monkeypatch)
    assert json.loads(results.read_text(encoding="utf-8"))["matching"] == "stemmed"
    old = json.loads(results.read_text(encoding="utf-8"))
    del old["matching"]  # results written before stemming carry no field: they were strict
    results.write_text(json.dumps(old), encoding="utf-8")
    capsys.readouterr()
    assert main(["--rematch", str(results), "--expected", str(expected)], review_fn=_never_called) == 0
    data = json.loads((out / "2026-12-05T1129_llama3_rematch.json").read_text(encoding="utf-8"))
    assert data["matching"] == "stemmed" and data["original_matching"] == "strict"
    printed = capsys.readouterr().out
    assert "original (strict)" in printed and "rematched (stemmed)" in printed
