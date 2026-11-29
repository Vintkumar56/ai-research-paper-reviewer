"""Run the reviewer on the owner's eval papers and compare raised issues with eval/expected_issues.yaml.

    python eval\\run_eval.py [--expected eval/expected_issues.yaml] [--papers-dir eval/papers] [--out-dir eval/results]

Writes eval/results/<YYYY-MM-DD>_<model>.json. These numbers are the only eval numbers the project may quote.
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

if __package__ in (None, ""):  # run as a script (`python eval\run_eval.py`): make `src` and `eval` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from eval.matching import ExpectedFile, match_paper, raised_issues  # noqa: E402
from src.config import Settings, load_settings  # noqa: E402
from src.llm.client import OllamaUnavailableError  # noqa: E402
from src.rag.store import IndexMissingError, StaleIndexError  # noqa: E402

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


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _settings_json(settings: Settings) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(settings).items()}


def main(argv: list[str] | None = None, review_fn: ReviewFn | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python eval\\run_eval.py", description="Expected-vs-raised issue eval")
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
    today = dt.date.today().isoformat()
    data = {
        "date": today,
        "git_commit": _git_commit(),
        "model": settings.model,
        "settings": _settings_json(settings),
        "n_papers": len(results),
        "papers": [r.model_dump() for r in results],
        "totals": totals,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{today}_{settings.model.replace(':', '-').replace('/', '-')}.json"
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
