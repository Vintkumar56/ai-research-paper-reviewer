"""The `review_section` worker: retrieve guidelines, then two structured LLM calls for ONE section."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.graph.deps import GraphDeps
from src.graph.state import NodeTiming, SectionOutcome, SectionTask
from src.llm.client import LLMConnectionError, LLMOutputError, PromptTooLongError, is_transient, structured_call
from src.llm.prompts import compliance_messages, review_messages
from src.llm.schemas import (
    CheckVerdict,
    ComplianceVerdicts,
    OutputContext,
    RejectedComment,
    SectionReview,
    split_review,
    split_verdicts,
    validate_review,
    validate_verdicts,
)
from src.parsing.sections import Section
from src.rag.checklist import Checklist, ChecklistItem
from src.rag.store import GuidelineStore, RetrievedPassage

QUERY_CHARS = 1500


def _writer():
    """LangGraph's custom stream writer, or a no-op outside a graph run (unit tests)."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except RuntimeError:
        return lambda _payload: None


def batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def checks_for_section(checklist: Checklist, section: Section) -> list[ChecklistItem]:
    return [i for i in checklist.items if i.method == "llm" and section.name in i.applies_to]


def retrieve_guidelines(section: Section, store: GuidelineStore, k: int) -> list[RetrievedPassage]:
    return store.search(f"{section.title}\n{section.text[:QUERY_CHARS]}", k)


def review_section_text(section: Section, passages: list[RetrievedPassage], venue: str,
                        deps: GraphDeps, llm=None,
                        paper_sections: frozenset[str] = frozenset()) -> tuple[SectionReview, list[RejectedComment]]:
    """The review with only usable comments, plus the comments rejected from the final answer.
    `paper_sections` (canonical names) lets validation reject suggestions to add a section that exists."""
    system, user = review_messages(section, passages, venue)
    ctx = OutputContext(section_text=section.text,
                        allowed_chunk_ids=frozenset(p.chunk.chunk_id for p in passages),
                        paper_sections=paper_sections)
    review = structured_call(llm or deps.llm, SectionReview, system, user, settings=deps.settings,
                             validate=lambda r: validate_review(r, ctx))
    split = split_review(review, ctx)
    return SectionReview(comments=split.kept), split.rejected


@dataclass
class JudgedChecks:
    verdicts: list[CheckVerdict] = field(default_factory=list)   # validated only
    invalid: dict[str, str] = field(default_factory=dict)        # check id -> reason it is unverified here
    errors: list[str] = field(default_factory=list)              # whole-call failures


def judge_section_checks(section: Section, checks: list[ChecklistItem], passages: list[RetrievedPassage],
                         venue: str, deps: GraphDeps, llm=None) -> JudgedChecks | None:
    if not checks:
        return None
    out = JudgedChecks()
    for batch in batches(checks, deps.settings.max_checks_per_call):
        try:
            split = _judge_call(section, batch, passages, venue, deps, llm)
        except (LLMOutputError, PromptTooLongError) as e:
            out.errors.append(f"compliance: {e}")
            out.invalid.update({c.id: f"whole LLM answer unusable: {e}" for c in batch})
            continue
        out.verdicts.extend(split.valid)
        out.invalid.update(split.invalid)
    return out


def _judge_call(section: Section, checks: list[ChecklistItem], passages: list[RetrievedPassage],
                venue: str, deps: GraphDeps, llm=None):
    store = deps.store_for(venue)
    shown = list(passages)
    have = {p.chunk.chunk_id for p in shown}
    for c in checks:
        cid = f"{venue}:{c.id}"
        if cid not in have:
            shown.append(RetrievedPassage(chunk=store.get(cid), score=1.0))
            have.add(cid)
    system, user = compliance_messages(section, checks, shown, venue)
    ctx = OutputContext(section_text=section.text, allowed_chunk_ids=frozenset(have),
                        expected_check_ids=frozenset(c.id for c in checks))
    answer = structured_call(llm or deps.llm, ComplianceVerdicts, system, user, settings=deps.settings,
                             validate=lambda v: validate_verdicts(v, ctx))
    return split_verdicts(answer, ctx)


def _attempt(runtime) -> int:
    info = getattr(runtime, "execution_info", None)
    return info.node_attempt if info is not None else 1


def _give_up_reason(exc: Exception, attempt: int, model: str) -> str:
    kind = "connection to Ollama failed" if isinstance(exc, LLMConnectionError) else "request timed out"
    return f"gave up after {attempt} attempt(s), the last with {model}: {kind}: {exc}"


def review_section_node(task: SectionTask, deps: GraphDeps, runtime=None) -> dict:
    """One section. A timeout or dropped connection is re-raised so the node's RetryPolicy runs it again;
    attempts after `llm_attempts` use the fallback model; on the last attempt the section is marked failed
    (its checks unverified) and the run goes on."""
    section, venue = task["section"], task["venue"]
    write = _writer()
    status = lambda s: write({"node": "review_section", "section": section.label, "status": s})  # noqa: E731
    attempt = _attempt(runtime)
    model, llm = deps.model_for(attempt)

    errors: list[str] = []
    review = None
    rejected: list[RejectedComment] = []
    judged = JudgedChecks()
    wanted = set(task["check_ids"])
    checks = [c for c in deps.checklist_for(venue).items if c.id in wanted]
    t_start = time.perf_counter()
    if attempt > 1:
        status(f"retrying (attempt {attempt} of {deps.max_attempts}, {model})")
    # Retrieval is CPU work and needs no LLM, so it runs while another section holds the lock.
    status("retrieving")
    passages = retrieve_guidelines(section, deps.store_for(venue), deps.settings.top_k)
    retrieval_s = time.perf_counter() - t_start
    waiting_since = time.perf_counter()
    with deps.llm_lock:
        t0 = time.perf_counter()
        calls_before = deps.llm_calls
        try:
            status("reviewing")
            try:
                review, rejected = review_section_text(section, passages, venue, deps, llm,
                                                       frozenset(task.get("paper_sections", ())))
            except (LLMOutputError, PromptTooLongError) as e:
                errors.append(f"review: {e}")
            if checks:
                status("checking")
                judged = judge_section_checks(section, checks, passages, venue, deps, llm)
        except Exception as e:
            if not is_transient(e) or attempt < deps.max_attempts:
                raise
            reason = _give_up_reason(e, attempt, model)
            review, rejected = None, []
            errors = [f"review: {reason}"]
            judged = JudgedChecks(invalid={c.id: f"LLM unavailable: {reason}" for c in checks},
                                  errors=[f"compliance: {reason}"] if checks else [])
            status("failed")
        seconds = time.perf_counter() - t0
        llm_calls = deps.llm_calls - calls_before
    outcome = SectionOutcome(section=section, passages=passages, review=review, verdicts=judged.verdicts,
                             errors=errors + judged.errors, compliance_failed=bool(judged.errors),
                             invalid_checks=judged.invalid, rejected_comments=rejected, model=model)
    timing = NodeTiming(node="review_section", label=section.label, seconds=round(seconds, 3),
                        lock_wait=round(t0 - waiting_since, 3), llm_calls=llm_calls,
                        retrieval_s=round(retrieval_s, 3))
    return {"outcomes": [outcome], "timings": [timing]}
