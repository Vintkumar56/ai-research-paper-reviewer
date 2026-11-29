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

    def __post_init__(self):
        if not isinstance(self.llm, CountingLLM):
            self.llm = CountingLLM(self.llm)
