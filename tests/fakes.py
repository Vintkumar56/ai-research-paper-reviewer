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
