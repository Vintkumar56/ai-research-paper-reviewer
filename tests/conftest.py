"""Shared fixtures: synthetic checklist, hash-embedding FAISS store, sample paper, fake LLM deps."""

from pathlib import Path

import pytest

from src.config import Settings
from src.graph.deps import GraphDeps
from src.parsing.paper import ParsedPaper
from src.parsing.sections import Section
from src.rag.checklist import load_checklist
from src.rag.corpus import checklist_chunks
from src.rag.store import GuidelineStore, build_index
from tests.fakes import HashEmbedder, ScriptedLLM

FIXTURE_DIR = Path("tests/fixtures/checklists")
METHODS_TEXT = (
    "We fine-tune a transformer with a learning rate of 3e-5 for 4 epochs. "
    "Hyperparameters were selected on the development set using grid search."
)
EXPERIMENTS_TEXT = (
    "We report accuracy on the test set. Results are averaged over five random seeds "
    "and we show standard deviations in Table 2."
)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(checklist_dir=FIXTURE_DIR, raw_dir=tmp_path / "raw", vector_dir=tmp_path / "vectors")


@pytest.fixture
def fixture_checklist():
    return load_checklist("test", FIXTURE_DIR)


@pytest.fixture
def hash_store(settings, fixture_checklist) -> GuidelineStore:
    emb = HashEmbedder()
    build_index("arr", checklist_chunks(fixture_checklist, FIXTURE_DIR / "test.yaml"), emb, settings.vector_dir)
    return GuidelineStore.load("arr", settings.vector_dir, emb)


@pytest.fixture
def sample_paper() -> ParsedPaper:
    sections = [
        Section(name="front_matter", title="Front matter", text="A Synthetic Test Paper\nAnonymous authors"),
        Section(name="abstract", title="Abstract", text="We test a reviewer on a synthetic paper. " * 5),
        Section(name="methods", title="2 Method", text=METHODS_TEXT),
        Section(name="experiments", title="3 Experiments", text=EXPERIMENTS_TEXT),
        Section(name="limitations", title="Limitations", text="Our study covers one language only. " * 8),
        Section(name="references", title="References", text="[1] A. Author. A referenced paper title. 2020."),
    ]
    text = "\n\n".join(f"# {s.title}\n{s.text}" for s in sections)
    return ParsedPaper(text=text, sections=sections, references=["[1] A. Author. A referenced paper title. 2020."])


@pytest.fixture
def make_deps(settings, hash_store, fixture_checklist):
    def _make(responses: list) -> GraphDeps:
        return GraphDeps(settings=settings, llm=ScriptedLLM(responses),
                         store_for=lambda venue: hash_store,
                         checklist_for=lambda venue: fixture_checklist)
    return _make
