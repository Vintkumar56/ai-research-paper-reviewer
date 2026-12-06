"""Everything a node needs from the outside world, injected (fakes in tests)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from src.config import Settings
from src.llm.client import CountingLLM
from src.rag.checklist import Checklist
from src.rag.store import GuidelineStore


@dataclass
class GraphDeps:
    settings: Settings
    llm: Any
    store_for: Callable[[str], GuidelineStore]
    checklist_for: Callable[[str], Checklist]
    # One section's LLM calls at a time: Ollama serves one request at a time on a 4 GB GPU.
    llm_lock: threading.Lock = field(default_factory=threading.Lock)
    fallback_llm: Any = None  # used for a section's last attempt when settings.fallback_model is set

    def __post_init__(self):
        if not isinstance(self.llm, CountingLLM):
            self.llm = CountingLLM(self.llm)
        if self.fallback_llm is not None and not isinstance(self.fallback_llm, CountingLLM):
            self.fallback_llm = CountingLLM(self.fallback_llm)

    @property
    def has_fallback(self) -> bool:
        return self.fallback_llm is not None and bool(self.settings.fallback_model)

    @property
    def max_attempts(self) -> int:
        """Attempts per section: `llm_attempts` with the main model, plus one with the fallback."""
        return self.settings.llm_attempts + (1 if self.has_fallback else 0)

    def model_for(self, attempt: int) -> tuple[str, Any]:
        """(model name, chat model) for a 1-indexed section attempt."""
        if self.has_fallback and attempt > self.settings.llm_attempts:
            return self.settings.fallback_model, self.fallback_llm
        return self.settings.model, self.llm

    @property
    def llm_calls(self) -> int:
        return self.llm.llm_calls + (self.fallback_llm.llm_calls if self.fallback_llm is not None else 0)
