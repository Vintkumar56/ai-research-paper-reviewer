"""Run the reviewer on the owner's eval papers and compare raised issues with eval/expected_issues.yaml.

    python -m eval.run_eval [--expected eval/expected_issues.yaml] [--papers-dir eval/papers] [--out-dir eval/results]

Writes eval/results/<YYYY-MM-DD>T<HHMM>_<model>.json (start time; a run never overwrites an earlier one,
a second run in the same minute gets a _2 suffix). These numbers are the only eval numbers the project may quote.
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

from eval.matching import ExpectedFile, match_paper, raised_issues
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


def _results_path(out_dir: Path, started: dt.datetime, model: str) -> Path:
    stem = f"{started:%Y-%m-%dT%H%M}_{model.replace(':', '-').replace('/', '-')}"
    path, n = out_dir / f"{stem}.json", 1
    while path.exists():
        n += 1
        path = out_dir / f"{stem}_{n}.json"
    return path


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _settings_json(settings: Settings) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(settings).items()}


def main(argv: list[str] | None = None, review_fn: ReviewFn | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run_eval", description="Expected-vs-raised issue eval")
    ap.add_argument("--expected", default="eval/expected_issues.yaml")
    ap.add_argument("--papers-dir", default="eval/papers")
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args(argv)
    expected_path, papers_dir, out_dir = Path(args.expected), Path(args.papers_dir), Path(args.out_dir)

    if not expected_path.is_file():
        return _fail(f"{expected_path} not found.", 2)
    try:
        expected = ExpectedFile.model_validate(yaml.safe_load(expected_path.read_text(encoding="utf-8")) or {})
    except (yaml.YAMLError, ValidationError) as e:
        return _fail(f"{expected_path} is not valid:\n{e}", 2)
    if not expected.papers:
        return _fail(f"{expected_path.as_posix()} has no papers yet. "
                     "The owner writes it by hand; nothing was run.", 2)
    missing = [p.file for p in expected.papers if not (papers_dir / p.file).is_file()]
    if missing:
        return _fail(f"paper file(s) not found in {papers_dir}: {', '.join(missing)}", 2)

    settings = load_settings()
    review = review_fn or default_review_fn(settings)
    started = _now().replace(microsecond=0)
    results = []
    try:
        for p in expected.papers:
            print(f"reviewing {p.file} ({p.venue}) ...", flush=True)
            report = review(str(papers_dir / p.file), p.venue)
            results.append(match_paper(p, raised_issues(report)))
    except OllamaUnavailableError as e:
        return _fail(str(e), 3)
    except (IndexMissingError, StaleIndexError) as e:
        return _fail(str(e), 4)

    totals = {
        "expected": sum(len(p.expected_issues) for p in expected.papers),
        "found": sum(len(r.found) for r in results),
        "missed": sum(len(r.missed) for r in results),
        "extra": sum(len(r.extra) for r in results),
    }
    data = {
        "date": started.date().isoformat(),
        "started_at": started.isoformat(),
        "git_commit": _git_commit(),
        "model": settings.model,
        "settings": _settings_json(settings),
        "n_papers": len(results),
        "papers": [r.model_dump() for r in results],
        "totals": totals,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = _results_path(out_dir, started, settings.model)
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    rows = [(r.file, str(len(p.expected_issues)), str(len(r.found)), str(len(r.missed)), str(len(r.extra)))
            for p, r in zip(expected.papers, results)]
    rows.append(("TOTAL", *(str(totals[k]) for k in ("expected", "found", "missed", "extra"))))
    width = max(len("file"), *(len(r[0]) for r in rows))
    print(f"\n{'file':{width}} | expected | found | missed | extra")
    for f, e, fo, m, x in rows:
        print(f"{f:{width}} | {e:>8} | {fo:>5} | {m:>6} | {x:>5}")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
