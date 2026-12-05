"""Assemble the review StateGraph and run it with real streaming events."""

from __future__ import annotations

import functools
from typing import Iterator

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from src.graph.deps import GraphDeps
from src.graph.judge import judge_node
from src.graph.nodes import aggregate_node, compliance_node, parse_node, plan_node, report_node, route_sections
from src.graph.section_worker import review_section_node
from src.graph.state import ReviewState, SectionTask
from src.llm.client import is_transient

NODE_NAMES = ("parse", "plan", "review_section", "compliance", "judge", "aggregate", "report")
# max_concurrency=1 deadlocks LangGraph 1.2.24 when streaming; 2 plus GraphDeps.llm_lock keeps
# llama3 working on one section at a time.
RUN_CONFIG = {"max_concurrency": 2}
STREAM_MODES = ["updates", "custom", "values"]


def build_graph(deps: GraphDeps):
    g = StateGraph(ReviewState)
    g.add_node("parse", functools.partial(parse_node, deps=deps))
    g.add_node("plan", functools.partial(plan_node, deps=deps))
    # Timeouts and dropped connections re-run the section; the node itself switches to the fallback
    # model and, on the last attempt, marks the section failed instead of raising.
    retry = RetryPolicy(max_attempts=deps.max_attempts, retry_on=is_transient,
                        initial_interval=deps.settings.llm_retry_wait_s, jitter=False)
    g.add_node("review_section", functools.partial(review_section_node, deps=deps), input_schema=SectionTask,
               retry_policy=retry)
    g.add_node("compliance", functools.partial(compliance_node, deps=deps))
    g.add_node("judge", functools.partial(judge_node, deps=deps))
    g.add_node("aggregate", functools.partial(aggregate_node, deps=deps))
    g.add_node("report", functools.partial(report_node, deps=deps))
    g.add_edge(START, "parse")
    g.add_edge("parse", "plan")
    g.add_conditional_edges("plan", route_sections, ["review_section", "compliance"])
    g.add_edge("review_section", "compliance")
    g.add_edge("compliance", "judge")
    g.add_edge("judge", "aggregate")
    g.add_edge("aggregate", "report")
    g.add_edge("report", END)
    return g.compile()


def stream_review(graph, file_path: str, venue: str) -> Iterator[dict]:
    """Yield LangGraph v2 stream chunks: {"type": "updates"|"custom"|"values", "ns": ..., "data": ...}."""
    yield from graph.stream({"file_path": file_path, "venue": venue}, config=RUN_CONFIG,
                            stream_mode=STREAM_MODES, version="v2")


def run_review(graph, file_path: str, venue: str) -> ReviewState:
    """Run once and return the final state (the last 'values' chunk); no second invocation."""
    final: ReviewState = {}
    for chunk in stream_review(graph, file_path, venue):
        if chunk["type"] == "values":
            final = chunk["data"]
    return final
