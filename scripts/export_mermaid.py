"""Write the review graph as Mermaid to docs/graph.mmd (no Ollama, no index needed).

Usage (repo root):  python scripts/export_mermaid.py
The README embeds this file; tests/test_readme.py fails if either is out of date.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings  # noqa: E402
from src.graph.build import build_graph  # noqa: E402
from src.graph.deps import GraphDeps  # noqa: E402

OUT = Path("docs/graph.mmd")


def mermaid_text() -> str:
    deps = GraphDeps(settings=Settings(), llm=None, store_for=None, checklist_for=None)  # never called
    return build_graph(deps).get_graph().draw_mermaid()


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(mermaid_text(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
