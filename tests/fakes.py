"""Test doubles: no torch download, no Ollama."""

from __future__ import annotations

import hashlib
import re

import numpy as np


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (L2-normalized)."""

    def __init__(self, dim: int = 64, name: str = "hash-embedder"):
        self.dim = dim
        self.name = name

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class _Bound:
    def __init__(self, owner: "ScriptedLLM"):
        self.owner = owner

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        from pydantic import BaseModel

        self.owner.calls.append(list(messages))
        if not self.owner.responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        item = self.owner.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, BaseModel):
            return {"raw": AIMessage(content=item.model_dump_json()), "parsed": item, "parsing_error": None}
        tag, raw = item
        assert tag == "bad"
        return {"raw": AIMessage(content=raw), "parsed": None, "parsing_error": ValueError(f"could not parse: {raw}")}


class ScriptedLLM:
    """Stands in for ChatOllama: returns scripted structured outputs in order.

    Each response is a BaseModel (parsed OK), ("bad", raw_text) (parsing_error),
    or an Exception (raised).
    """

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.bindings: list[tuple] = []
        self.calls: list[list] = []

    def with_structured_output(self, schema, *, method="json_schema", include_raw=False, **kw):
        self.bindings.append((schema, method, include_raw))
        return _Bound(self)


class _RuleBound:
    def __init__(self, owner: "RuleBasedLLM", schema):
        self.owner, self.schema = owner, schema

    def invoke(self, messages):
        import re as _re

        from langchain_core.messages import AIMessage

        from src.llm.schemas import CheckVerdict, ComplianceVerdicts, SectionReview

        user = messages[1].content
        with self.owner._lock:
            self.owner.calls.append((self.schema.__name__, _re.search(r"^SECTION: (.*)$", user, _re.M).group(1)))
            self.owner.active += 1
            self.owner.max_active = max(self.owner.max_active, self.owner.active)
        try:
            if self.owner.delay:
                import time as _time

                _time.sleep(self.owner.delay)  # test double only: lets parallel workers overlap if unguarded
        finally:
            with self.owner._lock:
                self.owner.active -= 1
        if self.schema is SectionReview:
            out = SectionReview(comments=[])
        else:
            ids = _re.findall(r"^- (\S+) \(rule passage \[(\S+?)\]\)", user, _re.M)
            out = ComplianceVerdicts(verdicts=[
                CheckVerdict(check_id=cid, paper_quote="", verdict="not_applicable", guideline_chunk_id=chunk,
                             rationale="Fake model: not applicable.")
                for cid, chunk in ids
            ])
        return {"raw": AIMessage(content=out.model_dump_json()), "parsed": out, "parsing_error": None}


class RuleBasedLLM:
    """Answers from the prompt itself: empty reviews, not_applicable for every listed check.
    Records (schema name, section label) per call, in call order, and the most calls in flight at once."""

    def __init__(self, delay: float = 0.0):
        import threading

        self.calls: list[tuple[str, str]] = []
        self.delay = delay
        self.active = 0       # calls in flight right now
        self.max_active = 0   # most calls ever in flight at once
        self._lock = threading.Lock()

    def with_structured_output(self, schema, *, method="json_schema", include_raw=False, **kw):
        return _RuleBound(self, schema)


class _FailingBound:
    def __init__(self, owner: "FailingLLM", schema):
        self.owner, self.inner = owner, owner.inner.with_structured_output(schema)

    def invoke(self, messages):
        import re as _re

        section = _re.search(r"^SECTION: (.*)$", messages[1].content, _re.M).group(1)
        with self.owner._lock:
            self.owner.attempts.append(section)
            fail = (self.owner.sections is None or section in self.owner.sections) and \
                (self.owner.fail_times is None or self.owner.failed < self.owner.fail_times)
            if fail:
                self.owner.failed += 1
        if fail:
            raise self.owner.exc_factory()
        return self.inner.invoke(messages)


class FailingLLM:
    """Wraps another fake and raises `exc_factory()` instead of answering: for the first `fail_times`
    calls (None = always), only for calls about `sections` (labels; None = all). Records every attempt."""

    def __init__(self, inner, exc_factory, *, fail_times: int | None = None, sections: set[str] | None = None):
        import threading

        self.inner, self.exc_factory = inner, exc_factory
        self.fail_times, self.sections = fail_times, sections
        self.failed = 0
        self.attempts: list[str] = []
        self._lock = threading.Lock()

    def with_structured_output(self, schema, *, method="json_schema", include_raw=False, **kw):
        return _FailingBound(self, schema)
