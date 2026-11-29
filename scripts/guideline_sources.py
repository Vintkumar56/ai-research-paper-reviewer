"""List the official guideline pages each checklist cites and whether a local copy exists.

Usage (repo root):  python scripts\\guideline_sources.py
Save each page as .md, .txt or .pdf under data/guidelines/raw/<venue>/<save_as>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings  # noqa: E402
from src.rag.checklist import Checklist, load_checklist  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checklist-dir", type=Path, default=settings.checklist_dir)
    ap.add_argument("--raw-dir", type=Path, default=settings.raw_dir)
    args = ap.parse_args(argv)

    for path in sorted(args.checklist_dir.glob("*.yaml")):
        cl: Checklist = load_checklist(path.stem, args.checklist_dir)
        print(f"\n== {cl.venue.upper()}: {cl.title}")
        for src in cl.sources:
            target = args.raw_dir / cl.venue / src.save_as
            status = "present" if target.exists() else "MISSING"
            print(f"  [{status:7}] {src.title}\n            {src.url}\n            -> {target.as_posix()}")
    print("\nDownload for personal use only. These files are gitignored; never commit them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
