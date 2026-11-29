import subprocess
import sys


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/guideline_sources.py", *args],
        capture_output=True, text=True, encoding="utf-8",
    )


def test_reports_missing_then_present(tmp_path):
    raw = tmp_path / "raw dir"
    out = _run("--checklist-dir", "tests/fixtures/checklists", "--raw-dir", str(raw))
    assert out.returncode == 0, out.stderr
    assert "MISSING" in out.stdout
    assert "https://example.org/formatting" in out.stdout
    (raw / "arr").mkdir(parents=True)
    (raw / "arr" / "formatting.md").write_text("x", encoding="utf-8")
    out = _run("--checklist-dir", "tests/fixtures/checklists", "--raw-dir", str(raw))
    assert "present" in out.stdout
    assert "MISSING" not in out.stdout
    assert "gitignored" in out.stdout
