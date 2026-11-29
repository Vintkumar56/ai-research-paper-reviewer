"""Everything a node needs from the outside world, injected (fakes in tests)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.config import Settings
from src.rag.checklist import Checklist
from src.rag.store import GuidelineStore


@dataclass
class GraphDeps:
    settings: Settings
    llm: Any
    store_for: Callable[[str], GuidelineStore]
    checklist_for: Callable[[str], Checklist]
