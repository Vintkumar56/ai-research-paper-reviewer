"""Render the review report (Markdown + JSON) from graph state only. Nothing is invented here."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from src.config import Settings
from src.llm.prompts import VENUE_NAMES
from src.rag.checklist import Checklist
from src.rag.corpus import GuidelineChunk
from src.rag.store import GuidelineStore

DISCLAIMER = ("Automated review by local llama3; verdicts can be wrong. "
              "Every point below links to its check and guideline source.")
ARR_NOTE = ("ARR checks assume an anonymized review version; "
            "camera-ready papers will fail anonymity checks by design.")
SCHEMA_VERSION = 1


def _citation(store: GuidelineStore, chunk_id: str | None) -> str:
    if not chunk_id:
        return ""
    try:
        return store.get(chunk_id).citation
    except KeyError:
        return chunk_id


SECTION_LABEL_CHARS = 48


def _short_title(title: str) -> str:
    """'IEEE Author Center (Conferences) - Structure your paper' -> 'Structure your paper';
    'ACL paper formatting guidelines (ACLPUB)' -> 'ACL paper formatting guidelines'."""
    title = title.rsplit(" - ", 1)[-1]
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def guideline_label(chunk: GuidelineChunk, checklist: Checklist) -> str:
    """A short human label for a guideline passage, e.g. 'IEEE · Structure your paper § Abstract'.
    The full file path stays in `citation` (report downloads)."""
    file = Path(chunk.source_file).name
    source = next((s for s in checklist.sources if chunk.source_url and str(s.url) == chunk.source_url), None)
    source = source or next((s for s in checklist.sources if s.save_as == file), None)
    title = _short_title(source.title) if source else Path(file).stem.replace("-", " ").replace("_", " ").capitalize()
    section = chunk.section
    if len(section) > SECTION_LABEL_CHARS:
        section = section[:SECTION_LABEL_CHARS].rstrip(" ,.;:") + "…"
    return f"{checklist.venue.upper()} · {title} § {section}"


def _label(store: GuidelineStore, checklist: Checklist, chunk_id: str | None) -> str:
    if not chunk_id:
        return ""
    try:
        return guideline_label(store.get(chunk_id), checklist)
    except KeyError:
        return chunk_id


def _cell(text: str | None) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def _notes(venue: str) -> list[str]:
    return [DISCLAIMER] + ([ARR_NOTE] if venue == "arr" else [])


def _score_text(cs) -> str:
    if cs.score is None:
        return "n/a (no applicable checks)"
    return (f"{cs.score} / 100 ({cs.passed_weight}/{cs.applicable_weight} weighted points; "
            f"{cs.passed} passed, {cs.failed} failed)")


def report_to_json(state, checklist: Checklist, store: GuidelineStore, settings: Settings) -> dict:
    venue = state["venue"]
    rules = {i.id: i.rule for i in checklist.items}
    checks = [
        {**r.model_dump(), "rule": rules.get(r.check_id, ""), "citation": _citation(store, r.guideline_chunk_id),
         "guideline_label": _label(store, checklist, r.guideline_chunk_id)}
        for r in state.get("check_results", [])
    ]
    sections = []
    for o in state.get("outcomes", []):
        comments = [
            {**c.model_dump(), "citation": _citation(store, c.guideline_chunk_id),
             "guideline_label": _label(store, checklist, c.guideline_chunk_id)}
            for c in (o.review.comments if o.review else [])
        ]
        sections.append({"label": o.section.label, "name": o.section.name, "model": o.model or settings.model,
                         "errors": o.errors, "comments": comments,
                         "rejected_comments": [r.model_dump() for r in o.rejected_comments]})
    reasons = Counter(r["reason"] for s in sections for r in s["rejected_comments"])
    paper = state.get("paper")
    return {
        "schema_version": SCHEMA_VERSION,
        "notes": _notes(venue),
        "venue": venue,
        "venue_name": VENUE_NAMES.get(venue, venue),
        "model": settings.model,
        "file": Path(state.get("file_path", "")).name,
        "score": state["score"].model_dump() if state.get("score") else None,
        "judge_flags": [f.model_dump() for f in state.get("judge_flags", [])],
        "plan": [{"section": t["section"].label, "check_ids": list(t["check_ids"])} for t in state.get("plan", [])],
        "checks": checks,
        "sections": sections,
        "comment_rejections": {"total": sum(reasons.values()), "by_reason": dict(sorted(reasons.items()))},
        "references": paper.references if paper else [],
        "timings": [t.model_dump() for t in state.get("timings", [])],
        "index": store.manifest,
    }


def render_markdown(state, checklist: Checklist, store: GuidelineStore, settings: Settings) -> str:
    data = report_to_json(state, checklist, store, settings)
    score = state["score"]
    lines = [f"# Review report: {data['file']}", ""]
    lines += [f"> {n}" for n in data["notes"]]
    lines += ["", f"- **Venue:** {data['venue_name']}", f"- **Model:** {data['model']} (local, via Ollama)"]
    fallback = [s for s in data["sections"] if s["model"] != data["model"]]
    if fallback:
        lines.append(f"- **Fallback model:** {fallback[0]['model']} reviewed "
                     f"{', '.join(s['label'] for s in fallback)} after {data['model']} timed out or was unreachable")
    lines += [f"- **File:** {data['file']}", "", "## Score", "",
              f"**Overall:** {_score_text(score.overall)}", ""]
    lines += ["| Category | Score |", "|---|---|"]
    lines += [f"| {cat} | {_score_text(cs)} |" for cat, cs in score.by_category.items()]

    lines += ["", "## Checks", "",
              "| Check | Rule | Verdict | Method | Evidence | Guideline |", "|---|---|---|---|---|---|"]
    for c in data["checks"]:
        evidence = c["evidence_quote"]
        if c["evidence_section"]:
            evidence = f"{evidence} ({c['evidence_section']})" if evidence else f"({c['evidence_section']})"
        lines.append(
            f"| {c['check_id']} | {_cell(c['rule'])} | **{c['verdict']}**: {_cell(c['rationale'])} | "
            f"{c['method']} | {_cell(evidence)} | {_cell(c['citation'])} |"
        )
    lines += ["", f"**Unverified (excluded from score):** {', '.join(score.unverified) or 'none'}",
              f"**Not applicable (excluded from score):** {', '.join(score.not_applicable) or 'none'}"]

    flags = data["judge_flags"]
    lines += ["", "## Judge flags (do not change the score)", "",
              "Rule-based checks of the combined output: contradictions between sections, the same weakness "
              "raised twice, failed sections, and sections reviewed by the fallback model.", ""]
    lines += [f"- **{f['kind']}:** {_cell(f['message'])}" for f in flags] or ["- none"]

    lines += ["", "## Review plan", "",
              "Made by the rule-based planner (no LLM): one sub-task per section part, with the venue's "
              "LLM checks whose scope names that section.", "", "| Section | Checks |", "|---|---|"]
    lines += [f"| {t['section']} | {', '.join(t['check_ids']) or '(review only)'} |" for t in data["plan"]]

    rej = data["comment_rejections"]
    detail = ", ".join(f"{k} {v}" for k, v in rej["by_reason"].items())
    lines += ["", "## Section comments (not scored)", "",
              f"Rejected comments: {rej['total']}" + (f" ({detail})" if detail else "")
              + ". A weakness needs a verbatim quote from the section and a concrete problem; "
                "any comment with a quote not in the section or an unknown guideline id is dropped.", ""]
    for s in data["sections"]:
        lines.append(f"### {s['label']}")
        if s["model"] != data["model"]:
            lines.append(f"- _Reviewed by the fallback model {s['model']}._")
        for err in s["errors"]:
            lines.append(f"- _LLM error:_ {_cell(err)}")
        if not s["comments"] and not s["errors"]:
            lines.append("- (no comments)")
        for c in s["comments"]:
            extra = []
            if c["paper_quote"]:
                extra.append(f'quote: "{_cell(c["paper_quote"])}"')
            if c["citation"]:
                extra.append(f"guideline: {_cell(c['citation'])}")
            suffix = f" ({'; '.join(extra)})" if extra else ""
            lines.append(f"- **{c['kind']}**: {_cell(c['text'])}{suffix}")
        if s["rejected_comments"]:
            lines.append(f"- _Rejected:_ {len(s['rejected_comments'])} ("
                         + ", ".join(r["reason"] for r in s["rejected_comments"]) + ")")
        lines.append("")

    refs = data["references"]
    lines += [f"## References found in the paper: {len(refs)}", "", "<details><summary>Show list</summary>", ""]
    lines += [f"{n}. {_cell(r)}" for n, r in enumerate(refs, start=1)]
    lines += ["", "</details>", "", "## Run details", "",
              "| Step | Item | Seconds | Retrieval (outside the lock, may overlap) | "
              "Lock wait (overlaps, not added) | LLM calls |", "|---|---|---|---|---|---|"]
    lines += [f"| {t['node']} | {_cell(t['label'])} | {t['seconds']} | {t.get('retrieval_s', 0.0)} | "
              f"{t.get('lock_wait', 0.0)} | {t.get('llm_calls', 0)} |" for t in data["timings"]]
    lines += ["", f"Sum of steps: {round(sum(t['seconds'] for t in data['timings']), 1)} s; "
                  f"LLM calls: {sum(t.get('llm_calls', 0) for t in data['timings'])}."]
    idx = data["index"] or {}
    lines += ["", f"Guideline index: {idx.get('count', '?')} chunks, built {idx.get('built_at', '?')}, "
                  f"fingerprint {str(idx.get('fingerprint', '?'))[:12]}, embeddings {idx.get('embed_model', '?')}."]
    return "\n".join(lines) + "\n"


def timing_summary(timings, wall_seconds: float) -> dict:
    """Steps + overhead = wall clock. Overhead is graph scheduling between steps, the CLI's own work and
    any guideline retrieval that did not overlap another section's LLM work. Retrieval and lock wait are
    listed but not added, because they can overlap another section's step time."""
    steps = round(sum(t.seconds for t in timings), 3)
    wall = round(wall_seconds, 3)
    return {
        "wall_seconds": wall,
        "steps_seconds": steps,
        "overhead_seconds": round(wall - steps, 3),
        "lock_wait_seconds": round(sum(t.lock_wait for t in timings), 3),
        "retrieval_seconds": round(sum(t.retrieval_s for t in timings), 3),
        "llm_calls": sum(t.llm_calls for t in timings),
    }
