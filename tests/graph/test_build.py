from dataclasses import replace
from pathlib import Path

import pytest

from src.graph.build import NODE_NAMES, build_graph, run_review, stream_review
from tests.fakes import RuleBasedLLM

FILLER = "This sentence is filler text for a test section body. "
PAPER_MD = (
    "# A Synthetic Paper\nAnonymous\n\n# Abstract\n" + FILLER * 4 + "\n"
    "# 1 Introduction\n" + FILLER * 4 + "\n# 2 Method\n" + FILLER * 4 + "\n"
    "# 3 Experiments\n" + ((FILLER * 150) + "\n\n") * 6 + "\n"
    "# Limitations\n" + FILLER * 6 + "\n# References\n[1] A. Author. A referenced paper title. 2020.\n"
)


@pytest.fixture
def paper_path(tmp_path) -> str:
    p = tmp_path / "paper.md"
    p.write_text(PAPER_MD, encoding="utf-8")
    return str(p)


@pytest.fixture
def deps(make_deps):
    return replace(make_deps([]), llm=RuleBasedLLM())


def test_graph_has_expected_nodes(deps):
    assert set(NODE_NAMES) <= set(build_graph(deps).get_graph().nodes)


def test_end_to_end_with_fakes(deps, paper_path):
    state = run_review(build_graph(deps), paper_path, "arr")
    assert state["report_markdown"].startswith("# Review report")
    assert state["score"] is not None
    assert len(state["outcomes"]) == len(state["section_parts"])
    assert {t.node for t in state["timings"]} >= set(NODE_NAMES)


def test_stream_emits_update_per_section_and_custom_status(deps, paper_path):
    chunks = list(stream_review(build_graph(deps), paper_path, "arr"))
    review_updates = [c for c in chunks if c["type"] == "updates" and "review_section" in c["data"]]
    final = [c for c in chunks if c["type"] == "values"][-1]["data"]
    assert len(review_updates) == len(final["section_parts"])
    assert any(c["type"] == "custom" for c in chunks)


def test_llm_work_is_sequential_per_section(deps, paper_path):
    run_review(build_graph(deps), paper_path, "arr")
    labels = [label for _, label in deps.llm.calls]
    seen, previous = set(), None
    for label in labels:
        if label != previous:
            assert label not in seen, f"calls for {label} were interleaved with another section"
            seen.add(label)
            previous = label


@pytest.mark.xfail(strict=True, reason="old app (src/agents, src/ui) still has time.sleep; removed in Task C3")
def test_no_sleep_in_src():
    offenders = [str(p) for p in Path("src").rglob("*.py") if "time.sleep" in p.read_text(encoding="utf-8")]
    assert offenders == []
