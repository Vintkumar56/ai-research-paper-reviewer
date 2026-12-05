"""Run the reviewer on the owner's eval papers and compare raised issues with eval/expected_issues.yaml.

    python -m eval.run_eval [--expected eval/expected_issues.yaml] [--papers-dir eval/papers] [--out-dir eval/results]
    python -m eval.run_eval --rematch eval/results/<results>.json [--expected eval/expected_issues.yaml]

Writes eval/results/<YYYY-MM-DD>T<HHMM>_<model>.json (start time; a run never overwrites an earlier one,
a second run in the same minute gets a _2 suffix), and each paper's full report JSON in
<that name>_reports/. Each paper lists the actual verdict of every expected check_id.
--rematch re-runs only the matching on a results file's saved reports (no LLM, no Ollama) and writes
<results name>_rematch.json next to it; the original file is never changed.
These numbers are the only eval numbers the project may quote.
Exit codes: 0 ok, 2 bad input (empty/invalid expected file, missing paper), 3 Ollama unavailable,
4 guideline index missing/stale.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable

import yaml
from pydantic import ValidationError

from eval.matching import MATCHING, ExpectedFile, PaperEvalResult, evaluate_report, evaluate_saved_result
from src.config import Settings, load_settings
from src.llm.client import OllamaUnavailableError
from src.rag.store import IndexMissingError, StaleIndexError

ReviewFn = Callable[[str, str], dict]


def default_review_fn(settings: Settings) -> ReviewFn:
    """Real reviewer: check Ollama once, then run the graph per paper and return its report JSON."""
    from src.cli import default_deps
    from src.graph.build import build_graph, run_review
    from src.llm.client import check_ollama

    state: dict = {}

    def review(file: str, venue: str) -> dict:
        if "graph" not in state:
            check_ollama(settings)
            state["deps"] = default_deps(settings)
            state["graph"] = build_graph(state["deps"])
        state["deps"].store_for(venue)  # fail fast on a missing/stale index
        return run_review(state["graph"], file, venue)["report_json"]

    return review


def _fail(msg: str, code: int) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _now() -> dt.datetime:
    return dt.datetime.now()


def _free_path(out_dir: Path, stem: str) -> Path:
    path, n = out_dir / f"{stem}.json", 1
    while path.exists():
        n += 1
        path = out_dir / f"{stem}_{n}.json"
    return path


def _results_path(out_dir: Path, started: dt.datetime, model: str) -> Path:
    return _free_path(out_dir, f"{started:%Y-%m-%dT%H%M}_{model.replace(':', '-').replace('/', '-')}")


def _report_name(paper_file: str) -> str:
    return paper_file.replace("\\", "/").replace("/", "__") + ".json"


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def _totals(expected: ExpectedFile, results: list[PaperEvalResult]) -> dict:
    return {
        "expected": sum(len(p.expected_issues) for p in expected.papers),
        "found": sum(len(r.found) for r in results),
        "missed": sum(len(r.missed) for r in results),
        "extra": sum(len(r.extra) for r in results),
    }


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _settings_json(settings: Settings) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(settings).items()}


def _load_expected(expected_path: Path) -> ExpectedFile | int:
    if not expected_path.is_file():
        return _fail(f"{expected_path} not found.", 2)
    try:
        expected = ExpectedFile.model_validate(yaml.safe_load(expected_path.read_text(encoding="utf-8")) or {})
    except (yaml.YAMLError, ValidationError) as e:
        return _fail(f"{expected_path} is not valid:\n{e}", 2)
    if not expected.papers:
        return _fail(f"{expected_path.as_posix()} has no papers yet. "
                     "The owner writes it by hand; nothing was run.", 2)
    return expected


def _print_table(expected: ExpectedFile, results: list[PaperEvalResult], totals: dict) -> None:
    rows = [(r.file, str(len(p.expected_issues)), str(len(r.found)), str(len(r.missed)), str(len(r.extra)))
            for p, r in zip(expected.papers, results)]
    rows.append(("TOTAL", *(str(totals[k]) for k in ("expected", "found", "missed", "extra"))))
    width = max(len("file"), *(len(r[0]) for r in rows))
    print(f"\n{'file':{width}} | expected | found | missed | extra")
    for f, e, fo, m, x in rows:
        print(f"{f:{width}} | {e:>8} | {fo:>5} | {m:>6} | {x:>5}")


def _print_side_by_side(old: dict, new: dict, old_name: str, new_name: str) -> None:
    """Per paper: found / missed / extra in the original results next to the rematched ones."""
    old_papers = {p["file"]: p for p in old.get("papers", [])}
    rows = []
    for p in new["papers"]:
        o = old_papers.get(p["file"], {})
        rows.append((p["file"], *(str(len(o.get(k, []))) for k in ("found", "missed", "extra")),
                     *(str(len(p[k])) for k in ("found", "missed", "extra"))))
    ot, nt = old.get("totals", {}), new["totals"]
    rows.append(("TOTAL", *(str(ot.get(k, "?")) for k in ("found", "missed", "extra")),
                 *(str(nt[k]) for k in ("found", "missed", "extra"))))
    width = max(len("file"), *(len(r[0]) for r in rows))
    print(f"\n{'':{width}} | {old_name:^22} | {new_name:^22}")
    print(f"{'file':{width}} | found | missed | extra  | found | missed | extra")
    for f, *n in rows:
        print(f"{f:{width}} | {n[0]:>5} | {n[1]:>6} | {n[2]:>5}  | {n[3]:>5} | {n[4]:>6} | {n[5]:>5}")


def _rematch(results_path: Path, expected: ExpectedFile) -> int:
    if not results_path.is_file():
        return _fail(f"results file {results_path} not found.", 2)
    try:
        old = json.loads(results_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return _fail(f"{results_path} is not valid JSON: {e}", 2)
    saved = {p["file"]: p for p in old.get("papers", [])}
    missing = [p.file for p in expected.papers if p.file not in saved]
    if missing:
        return _fail(f"paper(s) not in {results_path.name}: {', '.join(missing)}", 2)

    have_reports = all(saved[p.file].get("report_file") for p in expected.papers)
    results = []
    for p in expected.papers:
        entry = saved[p.file]
        if have_reports:
            report_path = results_path.parent / entry["report_file"]
            if not report_path.is_file():
                return _fail(f"saved report {report_path} not found.", 2)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            results.append(evaluate_report(p, report).model_copy(update={"report_file": entry["report_file"]}))
        else:
            results.append(evaluate_saved_result(p, entry))

    totals = _totals(expected, results)
    data = {
        "rematch_of": results_path.name,
        "matching": MATCHING,
        "original_matching": old.get("matching", "strict"),
        "source": "saved reports" if have_reports else
                  "results only (no saved reports): raised issues rebuilt from 'extra' and found check_id issues",
        "rematched_at": _now().replace(microsecond=0).isoformat(),
        "rematch_git_commit": _git_commit(),
        "model": old.get("model"),
        "original_git_commit": old.get("git_commit"),
        "original_started_at": old.get("started_at"),
        "n_papers": len(results),
        "papers": [r.model_dump() for r in results],
        "totals": totals,
    }
    out_path = _free_path(results_path.parent, f"{results_path.stem}_rematch")
    _write_json(out_path, data)
    _print_side_by_side(old, data, f"original ({data['original_matching']})", f"rematched ({MATCHING})")
    print(f"\nWrote {out_path}")
    return 0


def main(argv: list[str] | None = None, review_fn: ReviewFn | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run_eval", description="Expected-vs-raised issue eval")
    ap.add_argument("--expected", default="eval/expected_issues.yaml")
    ap.add_argument("--papers-dir", default="eval/papers")
    ap.add_argument("--out-dir", default="eval/results")
    ap.add_argument("--rematch", metavar="RESULTS_JSON",
                    help="re-run matching on a results file's saved reports; no review is run")
    args = ap.parse_args(argv)
    expected = _load_expected(Path(args.expected))
    if isinstance(expected, int):
        return expected
    if args.rematch:
        return _rematch(Path(args.rematch), expected)

    papers_dir, out_dir = Path(args.papers_dir), Path(args.out_dir)
    missing = [p.file for p in expected.papers if not (papers_dir / p.file).is_file()]
    if missing:
        return _fail(f"paper file(s) not found in {papers_dir}: {', '.join(missing)}", 2)

    settings = load_settings()
    review = review_fn or default_review_fn(settings)
    started = _now().replace(microsecond=0)
    reports, results = [], []
    try:
        for p in expected.papers:
            print(f"reviewing {p.file} ({p.venue}) ...", flush=True)
            report = review(str(papers_dir / p.file), p.venue)
            reports.append(report)
            results.append(evaluate_report(p, report))
    except OllamaUnavailableError as e:
        return _fail(str(e), 3)
    except (IndexMissingError, StaleIndexError) as e:
        return _fail(str(e), 4)

    out_path = _results_path(out_dir, started, settings.model)
    reports_dir = f"{out_path.stem}_reports"
    results = [r.model_copy(update={"report_file": f"{reports_dir}/{_report_name(r.file)}"}) for r in results]
    for r, report in zip(results, reports):
        _write_json(out_dir / r.report_file, report)

    totals = _totals(expected, results)
    data = {
        "date": started.date().isoformat(),
        "started_at": started.isoformat(),
        "git_commit": _git_commit(),
        "model": settings.model,
        "settings": _settings_json(settings),
        "matching": MATCHING,
        "n_papers": len(results),
        "papers": [r.model_dump() for r in results],
        "totals": totals,
    }
    _write_json(out_path, data)
    _print_table(expected, results, totals)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
