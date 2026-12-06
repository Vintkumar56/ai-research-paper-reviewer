"""The single Streamlit app: upload a paper, watch the LangGraph review run, read the cited report.

Start it with `python run_app.py` (or `streamlit run src/ui/app.py` from the repo root).
Look and feel come from .streamlit/config.toml (theme, self-hosted Inter font); no custom CSS.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.cli import default_deps  # noqa: E402
from src.config import VENUES, load_settings  # noqa: E402
from src.graph.build import build_graph, stream_review  # noqa: E402
from src.llm.client import OllamaUnavailableError, check_ollama  # noqa: E402
from src.llm.prompts import VENUE_NAMES  # noqa: E402
from src.parsing.extract import SUPPORTED_SUFFIXES, ExtractionError  # noqa: E402
from src.rag.store import IndexMissingError, StaleIndexError  # noqa: E402
from src.report import timing_summary  # noqa: E402
from src.ui.progress import ProgressLog, to_progress_events  # noqa: E402
from src.ui.view import (  # noqa: E402
    HOW_IT_WORKS,
    category_label,
    checks_rows,
    guideline_text,
    index_statuses,
    kind_badge,
    md_escape,
    score_cards,
    section_title,
    sidebar_badges,
    verdict_badge,
    verdict_counts,
)

VENUE_OPTIONS = [v.upper() for v in VENUES]  # IEEE, ACM, ARR
# Chart series colours in column order: passed, failed, unverified, n/a (same meaning as the badges).
CHART_COLUMNS = ["Passed", "Failed", "Unverified", "N/a"]
CHART_COLORS = ["#1a7f37", "#c62828", "#d97706", "#8b93a5"]


def sidebar(settings, deps) -> bool:
    """System status as compact badges. Returns True when Ollama and the model are ready."""
    try:
        check_ollama(settings)
        ready, message = True, ""
    except OllamaUnavailableError as e:
        ready, message = False, str(e)
    badges = sidebar_badges(ready, settings.model, index_statuses(deps.store_for, VENUES),
                            settings.reranker_model, message)
    with st.sidebar:
        st.subheader("System status", anchor=False, icon=":material/monitor_heart:")
        for b in badges:
            st.badge(b.label, icon=f":material/{b.icon}:", color=b.color)
            if b.detail and b.color != "green":
                st.caption(b.detail)
        st.caption(f"Context {settings.num_ctx} tokens · embeddings {settings.embed_model.split('/')[-1]} on CPU")
    return ready


def header(venue: str) -> None:
    st.title("Research paper reviewer", anchor=False, icon=":material/fact_check:")
    st.caption("Checks a paper against a venue's author guidelines with a local LLM. Every finding cites "
               "its guideline source and a quote from the paper.")
    with st.container(horizontal=True, gap="xsmall"):
        st.badge("Local · llama3", icon=":material/computer:", color="primary")
        st.badge("RAG + LangGraph", icon=":material/hub:", color="violet")
        st.badge(VENUE_NAMES.get(venue, venue.upper()), icon=":material/school:", color="gray")


def input_card(ready: bool):
    """Venue, upload and the Review button in one bordered card. Returns (venue, upload, clicked)."""
    with st.container(border=True):
        left, right = st.columns([1, 2], vertical_alignment="bottom")
        with left:
            venue_label = st.segmented_control("Venue", VENUE_OPTIONS, default="IEEE", required=True,
                                               key="venue")
            clicked_slot = st.empty()
        with right:
            upload = st.file_uploader("Paper", type=[s.lstrip(".") for s in SUPPORTED_SUFFIXES])
        clicked = clicked_slot.button("Review", type="primary", icon=":material/play_arrow:",
                                      width="stretch", disabled=not (ready and upload))
        if not ready:
            st.caption("Start Ollama to enable reviews (see the sidebar).")
    return (venue_label or "IEEE").lower(), upload, clicked


def how_it_works() -> None:
    """Empty state: what happens when you press Review."""
    st.subheader("How it works", anchor=False, icon=":material/route:")
    with st.container(horizontal=True, gap="small"):
        for n, (name, icon, text) in enumerate(HOW_IT_WORKS, start=1):
            with st.container(border=True, height="stretch"):
                st.markdown(f":material/{icon}: **{n}. {name}**")
                st.caption(text)


def run_review(upload, venue: str, settings) -> dict | None:
    """Stream the graph into an expanded st.status: a growing list of completed steps (planned tasks,
    finished sections, other graph steps) and the latest in-progress line. Returns None on error."""
    status = st.status("Reviewing...", expanded=True)
    with status:
        steps_slot = st.empty()
        current_slot = st.empty()
    log = ProgressLog()
    tmp_dir = tempfile.TemporaryDirectory()
    try:
        path = Path(tmp_dir.name) / Path(upload.name).name
        path.write_bytes(upload.getvalue())
        deps = default_deps(settings)
        check_ollama(settings)
        deps.store_for(venue)  # fail fast on a missing or stale index
        graph = build_graph(deps)
        t0 = time.perf_counter()
        final: dict = {}
        for chunk in stream_review(graph, str(path), venue):
            if chunk["type"] == "values":
                final = chunk["data"]
                continue
            for ev in to_progress_events(chunk, t0, time.perf_counter()):
                log.add(ev)
                steps_slot.markdown(log.markdown())
                if log.current:
                    current_slot.caption(f"Now: {log.current}")
                # Streamlit 1.67 clears `expanded` when it is omitted, so pass it (and the state) each time.
                status.update(label=f"Reviewing... {ev.label}", expanded=True, state="running")
        current_slot.empty()
        run = timing_summary(final.get("timings", []), time.perf_counter() - t0)
    except (OllamaUnavailableError, IndexMissingError, StaleIndexError, ExtractionError) as e:
        status.update(label="Review failed", state="error", expanded=False)
        st.error(str(e))
        return None
    finally:
        tmp_dir.cleanup()

    report_json = final["report_json"]
    report_json["run"] = run
    report_md = final["report_markdown"] + (
        f"\nWall clock: {run['wall_seconds']} s = steps {run['steps_seconds']} s + overhead "
        f"{run['overhead_seconds']} s; {run['llm_calls']} LLM calls.\n")
    status.update(label=f"Review complete in {run['wall_seconds']:.0f} s ({run['llm_calls']} LLM calls)",
                  state="complete", expanded=False)
    return {"report_json": report_json, "report_markdown": report_md, "file_name": upload.name}


def verdict_chart(counts: list[dict]) -> alt.Chart:
    """Stacked horizontal bars per category. Static (no zoom on scroll); full category labels."""
    order = [r["Category"] for r in counts]
    long = (pd.DataFrame(counts).melt("Category", value_vars=CHART_COLUMNS, var_name="Verdict", value_name="Checks")
            .query("Checks > 0"))
    long["rank"] = long["Verdict"].map(CHART_COLUMNS.index)
    return alt.Chart(long).mark_bar().encode(
        x=alt.X("Checks:Q", stack="zero", title="Checks", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Category:O", sort=order, title="", axis=alt.Axis(labelLimit=240)),
        color=alt.Color("Verdict:N", scale=alt.Scale(domain=CHART_COLUMNS, range=CHART_COLORS),
                        legend=alt.Legend(orient="bottom", title=None)),
        order=alt.Order("rank:Q"),
        tooltip=["Category", "Verdict", "Checks"],
    )


def overview(report: dict) -> None:
    """Score cards (overall most prominent) and a passed/failed/unverified chart per category."""
    score = report.get("score")
    if not score:
        return
    cards = score_cards(score)
    rest = cards[1:]
    # Every card has the same parts. The heading is bold Markdown because metric labels are truncated with
    # an ellipsis ("Ethics & reprod…"); the metric keeps its label, collapsed, for assistive technology.
    for col, card in zip(st.columns([1.4] + [1] * len(rest)), cards):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"**{card.label}**")
            st.metric(card.label, card.value, delta=card.detail, delta_color="off", delta_arrow="off",
                      label_visibility="collapsed")
            st.progress(card.progress)
    st.caption("Scores are weighted pass rates out of 100. Unverified and not-applicable checks are "
               "excluded from the score.")

    counts = verdict_counts(report["checks"])
    if counts:
        st.altair_chart(verdict_chart(counts),
                        alt="Checks per category: passed, failed, unverified and not applicable")

    for label, ids, verdict in (("Unverified", score["unverified"], "unverified"),
                                ("Not applicable", score["not_applicable"], "not_applicable")):
        badges = " ".join(f"{verdict_badge(verdict)} `{i}`" for i in ids) or "none"
        st.markdown(f"**{label}:** {badges}")


def summary_tab(report: dict) -> None:
    st.info(" ".join(report["notes"]), icon=":material/info:")
    st.caption(f"File {report['file']} · {report['venue_name']} · model {report['model']}")
    overview(report)

    st.subheader("Judge flags", anchor=False, icon=":material/gavel:")
    st.caption("Rule-based checks of the combined output (no LLM). Flags never change the score.")
    for flag in report.get("judge_flags", []):
        st.warning(flag["message"], title=flag["kind"].replace("_", " ").capitalize())
    if not report.get("judge_flags"):
        st.markdown("None.")

    plan = report.get("plan") or []
    if plan:
        st.subheader("Review plan", anchor=False, icon=":material/account_tree:")
        st.caption("Made by the rule-based planner: one sub-task per section part, with the checks that apply to it.")
        st.table({"Section": [t["section"] for t in plan],
                  "Checks": [", ".join(t["check_ids"]) or "(review only)" for t in plan]},
                 hide_index=True, border="horizontal", alt="Review plan: sections and the checks planned for each")

    rej = report.get("comment_rejections") or {}
    detail = ", ".join(f"{k} {v}" for k, v in rej.get("by_reason", {}).items())
    run = report.get("run")
    st.caption(f"Rejected comments: {rej.get('total', 0)}" + (f" ({detail})" if detail else "")
               + (f" · run: {run['wall_seconds']:.0f} s wall clock, {run['llm_calls']} LLM calls" if run else ""))


def checks_tab(report: dict) -> None:
    rows = checks_rows(report["checks"])
    if not rows:
        st.write("No checks were run.")
        return
    # st.table renders Markdown (verdict badges) and wraps long rationale and evidence text.
    st.table(pd.DataFrame(rows), hide_index=True, border="horizontal",
             alt="Checklist results: check id, verdict, rationale, evidence quote and guideline source")
    st.caption("An evidence quote is verified to appear in the paper; that does not prove it supports the "
               "verdict. The full guideline file paths are in the downloaded reports.")
    by_cat: dict[str, int] = {}
    for c in report["checks"]:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
    st.caption("Checks per category: " + ", ".join(f"{category_label(k)} {v}" for k, v in by_cat.items()))


def comments_tab(report: dict) -> None:
    st.caption("Section comments are not scored. Every comment needs a verbatim quote from the section and "
               "must be specific to this paper; other comments were rejected.")
    for s in report["sections"]:
        with st.expander(section_title(s)):
            for err in s["errors"]:
                st.warning(f"LLM error: {err}")
            if not s["comments"] and not s["errors"]:
                st.write("No comments.")
            for c in s["comments"]:
                with st.container(border=True):
                    st.markdown(f"{kind_badge(c['kind'])} {md_escape(c['text'])}")
                    if c.get("paper_quote"):
                        st.markdown(f"> {md_escape(c['paper_quote'])}")
                    if guideline_text(c):
                        st.caption(f":material/menu_book: {md_escape(guideline_text(c))}")
            if s.get("rejected_comments"):
                reasons = ", ".join(r["reason"] for r in s["rejected_comments"])
                st.caption(f"Rejected: {len(s['rejected_comments'])} ({reasons})")


def downloads_tab(result: dict) -> None:
    stem = Path(result["file_name"]).stem
    st.download_button("Download report (Markdown)", result["report_markdown"], file_name=f"{stem}_review.md",
                       mime="text/markdown", icon=":material/download:")
    st.download_button("Download report (JSON)",
                       json.dumps(result["report_json"], indent=1, ensure_ascii=False),
                       file_name=f"{stem}_review.json", mime="application/json", icon=":material/download:")


def results(result: dict) -> None:
    report = result["report_json"]
    st.subheader(f"Review of {result['file_name']}", anchor=False, icon=":material/description:")
    summary, checks, comments, downloads = st.tabs(["Summary", "Checks", "Section comments", "Downloads"])
    with summary:
        summary_tab(report)
    with checks:
        checks_tab(report)
    with comments:
        comments_tab(report)
    with downloads:
        downloads_tab(result)


def main() -> None:
    st.set_page_config(page_title="Research Paper Reviewer", page_icon=":material/fact_check:", layout="wide")
    settings = load_settings()
    deps = default_deps(settings)
    ready = sidebar(settings, deps)

    header_slot = st.container()  # filled after the venue picker so the badge shows the chosen venue
    venue, upload, clicked = input_card(ready)
    with header_slot:
        header(venue)

    if clicked and upload:
        result = run_review(upload, venue, settings)
        if result:
            st.session_state["result"] = result

    if "result" in st.session_state:
        results(st.session_state["result"])
    else:
        how_it_works()


main()
