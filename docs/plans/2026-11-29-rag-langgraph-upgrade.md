# RAG + LangGraph Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the keyword-matching "agents", fake progress and template output with a local, honest pipeline: guideline RAG (sentence-transformers + FAISS) feeding a LangGraph `StateGraph` whose nodes call llama3 through Ollama with JSON-schema structured outputs, producing a score computed only from rubric checks.

**Architecture:** A paper is parsed and split into sections that fit llama3's 8k context. A LangGraph `Send` fan-out runs one `review_section` worker per section. Each worker retrieves venue guideline passages from FAISS, then makes two structured LLM calls: one for review comments, one for pass/fail verdicts on that section's checklist items. A `compliance` node merges those verdicts with deterministic Python checks, `aggregate` computes the weighted score, and `report` renders Markdown/JSON in which every finding cites a guideline chunk (source file + section). A CLI (Phase A) and one Streamlit app (Phase C) consume real `graph.stream(...)` events.

**Tech Stack:** Python 3.12.2 (existing venv), LangGraph 1.2.24, langchain-ollama 1.2.0 (`ChatOllama.with_structured_output(..., method="json_schema", include_raw=True)`), Ollama 0.40.19 + `llama3:latest` (8B), sentence-transformers 6.3.0 (`all-MiniLM-L6-v2`, CPU), faiss-cpu 1.16.0 (`IndexFlatIP` on L2-normalized vectors), pymupdf4llm 2.2 (PDF→Markdown with headings), Pydantic 2.14, Streamlit 1.67, pytest 9.2.

**Spec:** The design is the "Design" section of this file. The owner limited this session to one file, so there is no separate spec document. Executors read the Design section before any task.

---

## Design

### Intent and why
This is a portfolio/CV project. It must actually do what it claims: a free, local reviewer that retrieves real venue guidelines, reviews a paper section by section with llama3, cites its evidence, and reports a score whose every point traces to a named check. An honest README and a self-written eval back the claims.

### Current state (verified 2026-11-29; corrections to the owner's brief in **bold**)
- The Streamlit app is launched by `run_app.py` → `src/ui/streamlit_app.py`. **Working PDF/DOCX/TXT extraction lives in `src/ingestion/pipeline.py` (PyMuPDF). `src/utils/paper_parser.py` imports `PyPDF2`, which is not installed, so it cannot be imported. `src/utils/file_handler.py` is imported by nothing and uses `pickle`.**
- `src/agents/*` are keyword/regex classes. `LLMConnector.generate()` (`src/utils/llm_connector.py:68`) is never called anywhere.
- `data/guidelines/ieee_conference_guidelines.md` is never read. **It has 24 bullets / 977 bytes (not ~35).**
- Fake time: **61 s of `time.sleep` in `evaluation_coordinator.py` (12 calls), plus 7.5 s in `streamlit_app.py:339-357` and 2 s in `emergency_app.py:59`.** There are also template citation network (`evaluation_coordinator.py:427-680`) and template comments.
- Four Streamlit apps. **`main_app.py` is also broken (imports `OllamaConnector`, `PaperReviewCrew`, `RAGEngine`, none of which exist). `src/ui/components.py` is imported by nothing.**
- Leftovers: `SIMPLIFICATION_SUMMARY.md`, `README_STREAMLIT.md`, **`analysis_metadata.db` in both repo root and `src/ui/` (both untracked/gitignored)**, an untracked `query` file, and **a tracked root `__init__.py` (breaks pytest rootdir package detection)**.
- **Tests: all 5 files fail at import (`src.rag`, `src.scoring`, `OllamaConnector`, `ReadinessCoordinator` don't exist) → 0 tests collected.**
- Hardware: i7-12700H, 15.7 GB RAM, RTX 3050 Laptop with 4 GB VRAM. `llama3:latest` is 4.66 GB, so it partially offloads to CPU, and Ollama serves one request at a time. Speed is measured in Task A14, never guessed.

### Goals
1. Guideline RAG over three venues (decided): **IEEE conference**, **ACM** (`acmart`/SIGCONF + ACM publication policies), **ACL Rolling Review** (formatting guidelines + Responsible NLP checklist).
2. LangGraph graph with real llama3 calls, every LLM output a validated Pydantic model, one retry.
3. Traceable scoring: weighted pass fraction over rubric checks. The LLM never emits a number.
4. No fake behaviour. Progress comes from graph stream events.
5. One Streamlit app.
6. pytest suite with a mocked LLM for every node, the retriever and the schemas, plus one `@pytest.mark.ollama` integration test.
7. Eval harness in which the owner writes `eval/expected_issues.yaml`.
8. Honest README with a Mermaid diagram generated from the compiled graph.

### Non-goals / anti-goals
- **No venue recommendation** (owner chose: user picks the venue; decided option A). A three-venue comparison table is a **stretch goal** (Task C6).
- **No citation network.** References are only extracted from the paper's real reference list and used for a count check and a plain list.
- No paid APIs, no API keys, no network calls at review time except to `localhost:11434`.
- Failure even if it "works": a score or finding that cannot be traced to a check + guideline chunk; eval numbers that weren't measured; any `time.sleep`; README claims the code doesn't support; checklist text copied verbatim from a publisher.

### Decisions made with the owner
- Venues: IEEE, ACM, ARR.
- User selects the venue before review. No recommender.
- Checklists: **Claude drafts them from the official pages during implementation. The owner reviews and edits each before it is committed.** The README states they were AI-drafted and owner-reviewed.
- Architecture: **Option 1**, a `Send` fan-out per section, each worker making 2 short LLM calls, run with `max_concurrency=1`, `ChatOllama` structured output, all calls through one `structured_call()`.
- Phase A ends with a CLI. The old app keeps running until Phase C replaces it, so every phase ends with something runnable.

### Decisions made by Claude (owner may override)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` on **CPU-only torch**. The corpus is a few hundred chunks, so a bigger model gains little, and CPU keeps the 4 GB GPU free for llama3. MiniLM truncates at 256 tokens, so official-doc chunks are ~180-word windows.
- **Index:** one FAISS `IndexFlatIP` per venue (`data/vector_store/<venue>/`). Chunk metadata goes in `chunks.json` and a `manifest.json` holds the embedder name and corpus fingerprint (no pickle). The index is written via `faiss.serialize_index` + Python file I/O to avoid C++ path handling of the space in `C:\Users\Vinit Kumar\...`.
- **Checklist item = rubric check.** Deterministic checks are plain Python. LLM checks get `pass | fail | not_applicable`, a verbatim quote from the paper (verified by substring match), and the chunk id of the guideline passage relied on.
- **Score** = 100 × Σweight(pass) / Σweight(pass + fail), overall and per category. `not_applicable` and `unverified` are excluded and listed in the report.
- **Multi-part / multi-section merge** for one LLM check: any `pass` → pass; else any `fail` → fail; else any `not_applicable` → n/a; no matching section or all calls failed → `unverified`.
- **Review comments** are unscored. A comment may cite a guideline chunk. If it does, the id must be one of the retrieved ids.
- **Token budget:** `estimate_tokens(text) = ceil(len(text)/3.5)` (conservative for English with the llama3 tokenizer). Section part budget is 2500 tokens. Prompts are refused before sending if they exceed `num_ctx (8192) − output reserve (1024)`.
- **PDF extraction** via `pymupdf4llm.to_markdown(..., header=False, footer=False, use_ocr=False)` so headings arrive as `#` lines. No OCR: scanned PDFs get a clear error.
- **Eval matching:** an expected issue names either a `check_id` (found if that check failed) or `section` + `keywords` (found if a weakness comment on that section contains all keywords, case-insensitive). Raised issues = failed checks + `weakness` comments. Raised issues matching no expectation are "extra".
- Mermaid in the README is produced by `graph.get_graph().draw_mermaid()`, and a test keeps them in sync.

### Left to the builder
Prompt wording (within the constraints in Task A9), Streamlit layout details, log messages, and internal helper names not listed in an Interfaces block.

---

## Global Constraints

- Work on branch `upgrade/rag-langgraph`; **one commit per step that changes files; never `git push`; never change repo visibility.** Claude-made commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Free and local only: no paid APIs, no API keys. The only runtime network target is Ollama at `http://localhost:11434`. Model downloads (pip, Hugging Face MiniLM) happen at install/index-build time.
- LLM: Ollama model `llama3`, `temperature=0`, `seed=42`, `num_ctx=8192`, structured output `method="json_schema"`. Exactly one retry on parse/validation failure. **Never send the whole paper in one call.**
- Every guideline finding cites a retrieved chunk as `source_file § section`. Score is computed only from `CheckResult`s.
- No `time.sleep` anywhere in `src/`. No template/canned reviewer text. No invented citations.
- Commit only paraphrased checklists (+ source URLs). Official documents live in gitignored `data/guidelines/raw/`.
- Never write content into `eval/expected_issues.yaml` (beyond the empty template), and never write eval numbers anywhere except as produced by `eval/run_eval.py`.
- Windows PowerShell 5.1 commands. All commands run from the repo root after `.\venv\Scripts\Activate.ps1`. Imports use the `src.` package prefix (no `sys.path` hacks except the one in `src/ui/app.py`, Task C2).

## Review Focus

1. **Ollama not running / llama3 not pulled.** The user expects a one-line actionable message (`ollama serve` / `ollama pull llama3`), exit code 3 in the CLI, a red sidebar status in the UI, and no stack trace. Tests: Task A7 (`test_check_ollama_*`), Task A13 (`test_cli_exit_code_when_ollama_down`).
2. **Scanned / image-only PDF.** The user expects "no extractable text (OCR not supported)", not a 0 score or an empty report. Test: Task A2 (`test_scanned_pdf_raises_no_text_error`).
3. **Very long section (e.g. a 6-page Experiments).** The user expects it split into parts, each prompt under the context limit, with verdicts merged. Tests: Task A3 (`test_fit_to_budget_splits_long_section`), Task A7 (`test_prompt_too_long_is_refused_before_call`), Task A8 (`test_merge_llm_verdicts_across_parts`).
4. **llama3 returns a fabricated quote, unknown chunk id or wrong check ids twice.** The user expects that check marked `unverified`, excluded from the score, shown in the report, and the run continuing. Tests: Task A6 (`test_validate_verdicts_rejects_*`), Task A7 (`test_structured_call_retries_once_then_raises`), Task A10 (`test_review_section_node_records_error_and_continues`).
5. **Index missing or stale after a checklist edit.** The user expects an error naming `python scripts\build_index.py --venue <v>`, never silently using old guidelines. Test: Task A5 (`test_load_raises_stale_when_fingerprint_differs`, `test_load_raises_missing`).

---

## Dependencies

| Package | Pin | Why | Weight |
|---|---|---|---|
| `torch` (CPU build) | `2.15.0` from `https://download.pytorch.org/whl/cpu` | required by sentence-transformers | **Heavy**: expect roughly 200–300 MB download, ~1 GB on disk (estimate; Task 0 measures and records the real numbers) |
| `sentence-transformers` | `6.3.0` | embeddings | **Medium-heavy**: pulls transformers, tokenizers, huggingface-hub, safetensors, scipy, scikit-learn. The first index build downloads MiniLM (~90 MB) to `%USERPROFILE%\.cache\huggingface` |
| `faiss-cpu` | `1.16.0` | vector index (Windows wheels on PyPI) | light (~15–20 MB) |
| `langgraph` | `1.2.24` | StateGraph, Send, streaming | light |
| `langchain-ollama` | `1.2.0` | `ChatOllama` structured output (pulls `langchain-core` 1.8.x, `ollama`, `httpx`) | light |
| `pymupdf4llm` | `2.2` (already in venv) | PDF → Markdown headings | light (pymupdf already present) |
| `pyyaml` | `6.0.4` | checklists, eval YAML | light |
| `pytest` | `9.2.0` (already in venv, not yet in requirements) | tests | light |

Kept and pinned to the installed versions in Task 0: `streamlit==1.67.0`, `pymupdf==2.2`, `pydantic==2.14.4`, `python-docx`, `loguru`, `requests`. Removed in Task C3: `pdfplumber`, `matplotlib`, `seaborn`, `plotly`, `networkx`, `wordcloud`, `python-dotenv` (each only used by deleted code; C3 greps to confirm). If `torch==2.15.0` has no cp312 Windows CPU wheel at execution time, install the newest available CPU wheel and record the version in requirements and the commit message.

## Deletion list (owner approval required, Task 0 and Task C3)

| Path | Tracked? | When | Reason |
|---|---|---|---|
| `tests/test_academic_reviewer.py`, `test_guideline_compliance.py`, `test_ingestion.py`, `test_rag.py`, `test_readiness_scoring.py` | yes | Task 0 | fail at import, test non-existent modules |
| `__init__.py` (repo root) | yes | Task 0 | makes pytest treat the repo as a package |
| `src/ui/streamlit_app.py`, `main_app.py`, `emergency_app.py`, `streamlit_app_clean.py`, `components.py` | yes | C3 | replaced by `src/ui/app.py` |
| `src/agents/` (all 6 files) | yes | C3 | keyword classes, fake sleeps, template output |
| `src/utils/llm_connector.py`, `paper_parser.py`, `file_handler.py`, `__init__.py` | yes | C3 | unused / unimportable / replaced |
| `src/ingestion/` (`pipeline.py`, `__init__.py`) | yes | C3 | extraction moved to `src/parsing/extract.py` in A2 |
| `data/guidelines/ieee_conference_guidelines.md` | yes | C3 | replaced by `data/guidelines/checklists/*.yaml` |
| `SIMPLIFICATION_SUMMARY.md`, `README_STREAMLIT.md` | yes | C3 | stale docs |
| `analysis_metadata.db`, `src/ui/analysis_metadata.db`, `query` | no (ignored) | C3 | local leftovers; plain `Remove-Item`, nothing to commit |

---

## File Structure (end state)

```
src/
  config.py                 Settings + VENUES
  cli.py                    `python -m src.cli review|doctor`
  report.py                 Markdown/JSON rendering from state only
  parsing/
    extract.py              file → text (PDF via pymupdf4llm, DOCX, TXT/MD)
    sections.py             Section, split_sections, fit_to_budget, estimate_tokens
    references.py           extract_references
    paper.py                ParsedPaper, parse_paper
  rag/
    checklist.py            ChecklistItem/Checklist schema + load_checklist
    corpus.py               GuidelineChunk, checklist_chunks, official_chunks, load_corpus, corpus_fingerprint
    embedder.py             Embedder protocol, MiniLMEmbedder
    store.py                build_index, GuidelineStore, RetrievedPassage, errors
  llm/
    schemas.py              ReviewComment, SectionReview, CheckVerdict, ComplianceVerdicts, validators
    client.py               make_llm, check_ollama, structured_call, errors
    prompts.py              review_messages, compliance_messages
  scoring/
    deterministic.py        run_deterministic
    score.py                CheckResult, ScoreReport, merge_llm_verdicts, compute_score
  graph/
    state.py                ReviewState, SectionTask, SectionOutcome, NodeTiming
    deps.py                 GraphDeps
    section_worker.py       retrieve/review/judge + review_section_node
    nodes.py                parse/split/compliance/aggregate/report nodes, route_sections
    build.py                build_graph, stream_review, run_review
  ui/
    progress.py             stream chunk → ProgressEvent
    app.py                  the single Streamlit app
scripts/
  guideline_sources.py      what to download, present/missing
  build_index.py            build per-venue FAISS indexes
  export_mermaid.py         docs/graph.mmd from the compiled graph
data/guidelines/checklists/{ieee,acm,arr}.yaml   (committed, paraphrased)
data/guidelines/raw/README.md                    (committed; rest gitignored)
eval/
  expected_issues.yaml      empty template, OWNER writes
  papers/SOURCES.md         licence/source table, OWNER fills
  matching.py, run_eval.py
  results/                  JSON written only by run_eval.py
tests/
  conftest.py, fakes.py, fixtures/
  parsing/ rag/ llm/ scoring/ graph/ ui/ eval/ integration/
pyproject.toml              pytest config only
```

---

# Phase A: RAG + LangGraph core (CV tracker task 6)

Phase A is done when `python -m src.cli review <paper.pdf> --venue arr` produces a cited report on your laptop and prints per-node timings, and `pytest -m "not ollama"` is green.

### Task 0: Branch, broken-test removal, dependencies, pytest config

**Files:**
- Delete: the 5 files in `tests/`, root `__init__.py` (approved via the Deletion list)
- Modify: `requirements.txt`, `.gitignore`
- Create: `pyproject.toml`, `tests/__init__.py` (empty), `tests/test_smoke.py`

**Interfaces:**
- Produces: the pytest marker `ollama`, `pythonpath = ["."]`, so tests import `src.*`.

- [ ] **Step 1: Owner approves the Deletion list above.** Do not continue without an explicit "approved" in chat.
- [ ] **Step 2: Create the branch**

Run: `git switch -c upgrade/rag-langgraph; git status`
Expected: `On branch upgrade/rag-langgraph`, clean tree.

- [ ] **Step 3: Delete the broken tests and root `__init__.py`; commit**

```powershell
git rm tests/test_academic_reviewer.py tests/test_guideline_compliance.py tests/test_ingestion.py tests/test_rag.py tests/test_readiness_scoring.py __init__.py
git commit -m "chore: remove tests that fail at import and stray root __init__"
```

- [ ] **Step 4: Write `pyproject.toml`** containing only `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, `pythonpath = ["."]`, `markers = ["ollama: needs a running Ollama with llama3 (skipped otherwise)"]`, `addopts = "-ra"`.
- [ ] **Step 5: Write `tests/test_smoke.py`**

```python
def test_heavy_deps_import_and_torch_is_cpu():
    import faiss, langgraph, langchain_ollama, sentence_transformers, pymupdf4llm, yaml  # noqa: F401
    import torch
    assert "+cpu" in torch.__version__ or not torch.cuda.is_available()
```

- [ ] **Step 6: Run it to verify it fails**

Run: `python -m pytest tests/test_smoke.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'faiss'` (or torch).

- [ ] **Step 7: Install the CPU torch build first, timed**

```powershell
Measure-Command { python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu } | Select-Object TotalSeconds
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Expected: a version ending in `+cpu`, then `False`. Note the seconds and the size of `venv\Lib\site-packages\torch` (`"{0:N0} MB" -f ((Get-ChildItem venv\Lib\site-packages\torch -Recurse | Measure-Object Length -Sum).Sum/1MB)`).

- [ ] **Step 8: Rewrite `requirements.txt`** with the pins from the Dependencies table (torch on its own line with a comment: `# install first: pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`). Pin `python-docx`, `loguru` and `requests` to the versions in `python -m pip freeze`. Leave the to-be-removed packages in place until C3.
- [ ] **Step 9: Install the rest, timed**

Run: `Measure-Command { python -m pip install -r requirements.txt } | Select-Object TotalSeconds`
Expected: completes. `python -m pip check` prints `No broken requirements found.`

- [ ] **Step 10: Run the smoke test**

Run: `python -m pytest tests/test_smoke.py -v`
Expected: PASS.

- [ ] **Step 11: `.gitignore`:** add `data/guidelines/raw/*`, `!data/guidelines/raw/README.md`, and `eval/papers/private/`.
- [ ] **Step 12: Commit.** The message records the measured install seconds and torch MB.

```powershell
git add pyproject.toml requirements.txt .gitignore tests/__init__.py tests/test_smoke.py
git commit -m "build: add RAG/LangGraph deps (CPU torch), pytest config, smoke test"
```

### Task A1: Settings

**Files:** Create `src/config.py`; Test `tests/test_config.py`

**Interfaces:**
- Produces:
```python
VENUES: tuple[str, ...] = ("ieee", "acm", "arr")
@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://localhost:11434"
    model: str = "llama3"
    num_ctx: int = 8192
    output_reserve_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 42
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    checklist_dir: Path = Path("data/guidelines/checklists")
    raw_dir: Path = Path("data/guidelines/raw")
    vector_dir: Path = Path("data/vector_store")
    section_token_budget: int = 2500
    top_k: int = 4
def load_settings() -> Settings   # env overrides: REVIEWER_OLLAMA_URL, REVIEWER_MODEL
```

- [ ] **Step 1: Failing tests:** `test_defaults` (assert `num_ctx == 8192`, `model == "llama3"`, `temperature == 0.0`, `section_token_budget == 2500`) and `test_env_override(monkeypatch)` (set `REVIEWER_MODEL=llama3:8b` → `load_settings().model == "llama3:8b"`).
- [ ] **Step 2:** `python -m pytest tests/test_config.py -v` → FAIL (`ModuleNotFoundError: src.config`).
- [ ] **Step 3:** Implement `src/config.py` with the interface above.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** `git add src/config.py tests/test_config.py; git commit -m "feat(config): settings with llama3 8k context defaults"`

### Task A2: Text extraction

**Files:** Create `src/parsing/__init__.py`, `src/parsing/extract.py`; Test `tests/parsing/test_extract.py`, `tests/parsing/__init__.py`

**Interfaces:**
- Produces:
```python
class ExtractionError(Exception): ...
class UnsupportedFormatError(ExtractionError): ...
class NoTextError(ExtractionError): ...
SUPPORTED_SUFFIXES = (".pdf", ".docx", ".txt", ".md")
def extract_text(path: Path) -> str
```
- PDF: `pymupdf4llm.to_markdown(str(path), header=False, footer=False, use_ocr=False)`. DOCX: paragraphs joined by `\n\n`, and paragraphs whose style name starts with `Heading` are prefixed with `# `. TXT/MD: `read_text(encoding="utf-8", errors="replace")`. If the stripped result is under 200 chars → `NoTextError("No extractable text found (scanned PDF?). OCR is not supported.")`.

- [ ] **Step 1: Failing tests** (fixtures built in `tmp_path`: PDFs via `pymupdf.open(); page.insert_text(...)`, DOCX via `python-docx`; include a path containing a space, e.g. `tmp_path / "my paper.pdf"`):
  - `test_pdf_text_extracted`: the PDF contains "Introduction" and a ~300-char paragraph → both appear in the output.
  - `test_docx_heading_becomes_markdown_heading`: a `Heading 1` "Methods" → `"# Methods"` in the output.
  - `test_txt_read_utf8`: `"Résumé"` round-trips.
  - `test_scanned_pdf_raises_no_text_error`: a PDF with only a drawn rectangle → `pytest.raises(NoTextError)`.
  - `test_unsupported_suffix`: `.pptx` → `UnsupportedFormatError`.
- [ ] **Step 2:** `python -m pytest tests/parsing/test_extract.py -v` → FAIL.
- [ ] **Step 3:** Implement `extract_text`.
- [ ] **Step 4:** Same command → PASS. Then a manual check on one real two-column PDF: `python -c "from pathlib import Path; from src.parsing.extract import extract_text; t=extract_text(Path(r'<some paper>.pdf')); print([l for l in t.splitlines() if l.startswith('#')][:20])"`. Expected: real section headings listed. If none appear, note it for Task A3's numbered-heading fallback.
- [ ] **Step 5:** `git add src/parsing tests/parsing; git commit -m "feat(parsing): extract text from PDF/DOCX/TXT with clear no-text error"`

### Task A3: Sections, token budget, references, ParsedPaper

**Files:** Create `src/parsing/sections.py`, `src/parsing/references.py`, `src/parsing/paper.py`; Test `tests/parsing/test_sections.py`, `tests/parsing/test_references.py`

**Interfaces:**
- Produces:
```python
CANONICAL = ("front_matter","abstract","introduction","related_work","methods","experiments",
             "discussion","conclusion","limitations","ethics","acknowledgments","references",
             "appendix","body","other")
class Section(BaseModel):
    name: str; title: str; text: str; part: int = 1; total_parts: int = 1
    @property
    def label(self) -> str   # "Methods (part 2/3)" when total_parts > 1 else title
def canonical_name(heading: str) -> str
def split_sections(text: str) -> list[Section]
def estimate_tokens(text: str) -> int          # math.ceil(len(text) / 3.5)
def fit_to_budget(sections: list[Section], budget: int) -> list[Section]
def extract_references(sections: list[Section]) -> list[str]
class ParsedPaper(BaseModel): text: str; sections: list[Section]; references: list[str]
def parse_paper(path: Path) -> ParsedPaper
```
- Top-level heading = a markdown heading at the shallowest `#` level present; or a line ≤ 80 chars matching `^(\d+|[IVX]+)\.?\s+\S` (no dotted sub-number); or a known name alone on a line (Abstract, References, Bibliography, Limitations, Acknowledgments/Acknowledgements, Ethics Statement, Ethical Considerations, Appendix). Sub-headings stay inside their parent. Text before the first heading → `front_matter`. No headings at all → one `Section(name="body", title="Body")`.
- `canonical_name` maps keywords (e.g. "approach", "proposed", "method", "model" → `methods`; "experiment", "results", "evaluation" → `experiments`). Unknown → `other`.
- `fit_to_budget` splits at `\n\n`, then at sentence ends, then hard character cuts. Every output part has `estimate_tokens(text) <= budget`. Parts are numbered `part`/`total_parts`.
- References: entries split at `^\[\d+\]`, `^\d+\.\s`, or blank lines. Entries under 20 chars are dropped.

- [ ] **Step 1: Failing tests:**
  - `test_markdown_headings_split`: `"# Abstract\nA...\n# 1 Introduction\nB...\n## 1.1 Scope\nC...\n# 2 Method\nD..."` → names `["abstract","introduction","methods"]`, and "C..." is inside introduction.
  - `test_numbered_and_roman_headings`: `"I. INTRODUCTION"` and `"3 Experiments"` are detected.
  - `test_no_headings_gives_body`: plain prose → exactly one section named `body`.
  - `test_front_matter_kept`: title/authors before Abstract → first section `front_matter`.
  - `test_limitations_and_ethics_canonical`: `"Limitations"` → `limitations`, `"Ethics Statement"` → `ethics`.
  - `test_fit_to_budget_splits_long_section`: a 20 000-char section with budget 2500 → ≥3 parts, `all(estimate_tokens(p.text) <= 2500 ...)`, labels `"Experiments (part 1/N)"`, and the concatenated text keeps every paragraph.
  - `test_fit_to_budget_single_giant_paragraph`: 30 000 chars with no newline or period → still within budget.
  - `test_extract_references_bracketed`: three `[n]` entries → 3 strings.
- [ ] **Step 2:** `python -m pytest tests/parsing -v` → new tests FAIL.
- [ ] **Step 3:** Implement the three modules.
- [ ] **Step 4:** `python -m pytest tests/parsing -v` → PASS.
- [ ] **Step 5:** `git add src/parsing tests/parsing; git commit -m "feat(parsing): section splitting, token budget parts, reference extraction"`

### Task A4: Checklist schema + three drafted checklists (owner review gate)

**Files:** Create `src/rag/__init__.py`, `src/rag/checklist.py`, `tests/fixtures/checklists/test.yaml`, `data/guidelines/checklists/ieee.yaml`, `acm.yaml`, `arr.yaml`; Test `tests/rag/test_checklist.py`, `tests/rag/test_real_checklists.py`

**Interfaces:**
- Consumes: `VENUES`, `CANONICAL`.
- Produces:
```python
Category = Literal["formatting", "structure", "ethics_reproducibility", "presentation"]
DeterministicKind = Literal["section_present", "section_absent", "abstract_max_words", "front_matter_label", "min_references"]  # section_absent added 2026-11-29 (owner)
class DeterministicSpec(BaseModel): kind: DeterministicKind; params: dict[str, str | int]
class ChecklistItem(BaseModel):
    id: str                      # ^(IEEE|ACM|ARR)-[A-Z]+-\d{2}$
    category: Category
    rule: str                    # own-words paraphrase, max 300 chars
    applies_to: list[str]        # CANONICAL names, or ["paper"] (deterministic only)
    method: Literal["deterministic", "llm"]
    deterministic: DeterministicSpec | None = None
    weight: int                  # 1..3
    source_url: HttpUrl
    source_section: str
class Source(BaseModel): title: str; url: HttpUrl; save_as: str; notes: str = ""
class Checklist(BaseModel):
    venue: Literal["ieee", "acm", "arr"]; title: str; drafted_note: str
    sources: list[Source]; items: list[ChecklistItem]
def load_checklist(venue: str, checklist_dir: Path) -> Checklist
```
- Validators (a single `model_validator` on `Checklist`, plus field validators): ids unique; id prefix matches venue; `method == "deterministic"` ⇔ `deterministic` is set; `llm` items may not use `"paper"`; every `applies_to` value in `CANONICAL` or `"paper"`; **at most 8 `llm` items apply to any one canonical section** (bounds the compliance prompt).

- [ ] **Step 1: Failing tests** in `tests/rag/test_checklist.py` using `tests/fixtures/checklists/test.yaml` (venue `arr`, 4 items: 2 deterministic, 2 llm; synthetic text, clearly marked as test data): `test_loads_fixture`, `test_duplicate_ids_rejected`, `test_llm_item_cannot_target_paper`, `test_deterministic_requires_spec`, `test_prefix_must_match_venue`, `test_max_eight_llm_items_per_section`.
- [ ] **Step 2:** `python -m pytest tests/rag/test_checklist.py -v` → FAIL.
- [ ] **Step 3:** Implement `src/rag/checklist.py`.
- [ ] **Step 4:** Same command → PASS. Commit: `git add src/rag tests/rag tests/fixtures; git commit -m "feat(rag): checklist schema and loader"`.
- [ ] **Step 5: Write `tests/rag/test_real_checklists.py`**, parametrized over `VENUES`: loads without error; ≥ 12 items (ACM: ≥ 9, owner decision 2026-11-29, see Risks #9); ≥ 4 deterministic; every item has `source_url` and `source_section`; `drafted_note` mentions "AI-drafted" and "reviewed by". Plus `test_rules_are_paraphrased`: for each venue, if `data/guidelines/raw/<venue>/` holds text files, no rule shares a run of 8 consecutive words (lowercased, punctuation stripped) with them (`pytest.skip` when raw docs are absent).
- [ ] **Step 6: Draft `ieee.yaml`.** Read the official IEEE conference author pages (candidates, verify at drafting time: `https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/` and the IEEE conference template page `https://www.ieee.org/conferences/publishing/templates.html`). Write every `rule` in your own words. Take numeric values (abstract word limits etc.) only from the page, and cite the section heading. Fill `sources` with each URL and `save_as`. `drafted_note: "AI-drafted from the listed sources on <date>; reviewed by <owner> on <date>."`
- [ ] **Step 7: OWNER REVIEW.** Show the owner the file. The owner edits and approves. Do not commit before an explicit approval. Then run `python -m pytest tests/rag/test_real_checklists.py -k ieee -v` → PASS, then `git add data/guidelines/checklists/ieee.yaml; git commit -m "data: IEEE conference checklist (paraphrased, owner-reviewed)"`.
- [ ] **Step 8: Draft `acm.yaml`** the same way (candidates: `https://www.acm.org/publications/proceedings-template` for `acmart`/sigconf requirements incl. CCS concepts and keywords; `https://www.acm.org/publications/policies` for authorship/citation policies).
- [ ] **Step 9: OWNER REVIEW → test `-k acm` → commit** (`data: ACM checklist (paraphrased, owner-reviewed)`).
- [ ] **Step 10: Draft `arr.yaml`** (candidates: `https://acl-org.github.io/ACLPUB/formatting.html`, `https://aclrollingreview.org/cfp`, `https://aclrollingreview.org/responsibleNLPresearch/`). It must include a deterministic `section_present: limitations` item (ARR requires a Limitations section) and LLM items derived from the Responsible NLP checklist, scoped to `methods`/`experiments`/`ethics`.
- [ ] **Step 11: OWNER REVIEW → `python -m pytest tests/rag -v` → commit** (`data: ARR checklist (paraphrased, owner-reviewed)`).

### Task A5: Guideline corpus, embedder, FAISS store, scripts

**Files:** Create `src/rag/corpus.py`, `src/rag/embedder.py`, `src/rag/store.py`, `scripts/guideline_sources.py`, `scripts/build_index.py`, `data/guidelines/raw/README.md`, `tests/fakes.py`; Test `tests/rag/test_corpus.py`, `tests/rag/test_store.py`

**Interfaces:**
- Consumes: `Checklist`, `load_checklist`, `extract_text`, `split_sections`, `Settings`.
- Produces:
```python
class GuidelineChunk(BaseModel):
    chunk_id: str        # checklist: f"{venue}:{item.id}"; official: f"{venue}:{file_stem}#{n}"
    venue: str; kind: Literal["checklist", "official"]
    source_file: str     # repo-relative POSIX path
    section: str; text: str; source_url: str | None = None
    @property
    def citation(self) -> str   # f"{source_file} § {section}"
def checklist_chunks(cl: Checklist, path: Path) -> list[GuidelineChunk]
def official_chunks(venue: str, raw_dir: Path) -> list[GuidelineChunk]   # *.pdf|*.md|*.txt; 180-word windows, 30 overlap, section = nearest heading
def load_corpus(venue: str, settings: Settings) -> list[GuidelineChunk]
def corpus_fingerprint(chunks: list[GuidelineChunk], embed_model: str) -> str   # sha256 over model + ids + texts

class Embedder(Protocol):
    name: str; dim: int
    def encode(self, texts: list[str]) -> np.ndarray   # float32, shape (n, dim), L2-normalized
class MiniLMEmbedder:      # lazy SentenceTransformer(name, device="cpu"); encode(..., normalize_embeddings=True); dim 384
    def __init__(self, model_name: str): ...

class RetrievedPassage(BaseModel): chunk: GuidelineChunk; score: float
class IndexMissingError(RuntimeError): ...
class StaleIndexError(RuntimeError): ...
def build_index(venue: str, chunks: list[GuidelineChunk], embedder: Embedder, vector_dir: Path) -> Path
class GuidelineStore:
    @classmethod
    def load(cls, venue: str, vector_dir: Path, embedder: Embedder, expected_fingerprint: str | None = None) -> "GuidelineStore"
    def search(self, query: str, k: int) -> list[RetrievedPassage]   # sorted by score desc
    def get(self, chunk_id: str) -> GuidelineChunk                    # KeyError if unknown
```
- On-disk layout: `vector_dir/<venue>/index.faiss` (bytes of `faiss.serialize_index`), `chunks.json`, `manifest.json` (`{"venue","embed_model","dim","count","fingerprint","built_at"}`). Loading uses `faiss.deserialize_index(np.frombuffer(bytes, dtype="uint8"))`. Error messages contain `python scripts\build_index.py --venue <venue>`.
- `tests/fakes.py: HashEmbedder(dim=64)`. It hashes lowercase word tokens into buckets and L2-normalizes, is deterministic, and needs no torch download.

- [ ] **Step 1: Failing tests:**
  - `test_checklist_chunks_ids_and_citation`: fixture checklist → ids `arr:ARR-...`, `citation` contains `tests/fixtures/checklists/test.yaml §`.
  - `test_official_chunks_windows`: a 500-word `.md` with two headings in `tmp_path/arr/` → ≥3 chunks, each ≤ 180 words, `section` equals the governing heading.
  - `test_load_corpus_without_raw_docs_uses_checklist_only`.
  - `test_build_and_search_roundtrip` (`HashEmbedder`, path under `tmp_path / "with space"`): querying an item's exact rule text returns that chunk first.
  - `test_load_raises_missing` → `IndexMissingError`, message contains `build_index.py --venue arr`.
  - `test_load_raises_stale_when_fingerprint_differs` → `StaleIndexError`.
  - `test_load_raises_stale_when_embedder_differs`.
- [ ] **Step 2:** `python -m pytest tests/rag -v` → new tests FAIL.
- [ ] **Step 3:** Implement corpus, embedder, store, and `tests/fakes.py::HashEmbedder`.
- [ ] **Step 4:** `python -m pytest tests/rag -v` → PASS.
- [ ] **Step 5: Scripts.** `scripts/guideline_sources.py` reads every checklist's `sources` and prints `venue | title | url | data/guidelines/raw/<venue>/<save_as> | present/missing`, plus a reminder: "Download for personal use only; these files are gitignored." `scripts/build_index.py --venue {ieee,acm,arr,all}` loads the corpus, builds with `MiniLMEmbedder`, and prints `venue: N chunks (M official), fingerprint ...`. `data/guidelines/raw/README.md` explains the folder, the copyright reason, and the two commands.
- [ ] **Step 6: Manual verification**

```powershell
python scripts\guideline_sources.py
python scripts\build_index.py --venue all
Get-ChildItem data\vector_store -Recurse | Select-Object FullName, Length
```
Expected: a table of sources (missing is fine), three venue folders each with `index.faiss`, `chunks.json`, `manifest.json`. The first run downloads MiniLM.

- [ ] **Step 7:** `git add src/rag scripts data/guidelines/raw/README.md tests/rag tests/fakes.py; git commit -m "feat(rag): guideline corpus, MiniLM embedder, per-venue FAISS store"`

### Task A6: LLM output schemas + evidence validation

**Files:** Create `src/llm/__init__.py`, `src/llm/schemas.py`; Test `tests/llm/test_schemas.py`

**Interfaces:**
- Produces:
```python
class ReviewComment(BaseModel):
    kind: Literal["strength", "weakness", "suggestion"]
    text: str = Field(min_length=10, max_length=500)
    paper_quote: str = Field(default="", max_length=300)
    guideline_chunk_id: str | None = None
class SectionReview(BaseModel): comments: list[ReviewComment] = Field(max_length=6)
class CheckVerdict(BaseModel):
    check_id: str
    verdict: Literal["pass", "fail", "not_applicable"]
    paper_quote: str = Field(default="", max_length=300)
    guideline_chunk_id: str
    rationale: str = Field(min_length=5, max_length=300)
class ComplianceVerdicts(BaseModel): verdicts: list[CheckVerdict]
@dataclass(frozen=True)
class OutputContext: section_text: str; allowed_chunk_ids: frozenset[str]; expected_check_ids: frozenset[str] = frozenset()
class InvalidOutput(ValueError): ...
def quote_in_text(quote: str, text: str) -> bool     # casefold, collapse whitespace, strip surrounding quotes/punctuation, then substring
def validate_review(review: SectionReview, ctx: OutputContext) -> None
def validate_verdicts(v: ComplianceVerdicts, ctx: OutputContext) -> None
```
- Rules: every non-empty `paper_quote` must satisfy `quote_in_text`. `pass` verdicts require a non-empty quote. Every chunk id must be in `allowed_chunk_ids`. The verdict check ids must equal `expected_check_ids` exactly (no missing, no extra, no duplicates). `InvalidOutput` messages name the offending field and value, because they are fed back to the model on retry.

- [ ] **Step 1: Failing tests:** `test_schema_json_has_required_fields` (`CheckVerdict.model_json_schema()["required"]` includes `check_id`, `verdict`, `guideline_chunk_id`, `rationale`); `test_quote_in_text_tolerates_whitespace_and_case`; `test_validate_verdicts_rejects_fabricated_quote`; `test_validate_verdicts_rejects_unknown_chunk_id`; `test_validate_verdicts_rejects_missing_and_extra_check_ids`; `test_pass_requires_quote`; `test_fail_without_quote_ok`; `test_validate_review_rejects_unknown_chunk_id`; `test_review_comment_max_six`.
- [ ] **Step 2:** `python -m pytest tests/llm/test_schemas.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/llm tests/llm; git commit -m "feat(llm): pydantic output schemas with quote and citation validation"`

### Task A7: `structured_call`, `make_llm`, `check_ollama`

**Files:** Create `src/llm/client.py`; Modify `tests/fakes.py` (add `ScriptedLLM`); Test `tests/llm/test_client.py`

**Interfaces:**
- Consumes: `Settings`, `estimate_tokens`, `InvalidOutput`.
- Produces:
```python
class LLMOutputError(RuntimeError):
    def __init__(self, schema_name: str, last_error: str, raw_text: str): ...
class PromptTooLongError(ValueError): ...
class OllamaUnavailableError(RuntimeError): ...
def make_llm(settings: Settings) -> ChatOllama   # model, base_url, temperature, num_ctx, seed
def check_ollama(settings: Settings) -> None      # GET {ollama_url}/api/tags (timeout 3 s); raises OllamaUnavailableError with
                                                  # "Ollama is not running. Start it with: ollama serve" or
                                                  # "Model 'llama3' not found. Run: ollama pull llama3"
T = TypeVar("T", bound=BaseModel)
def structured_call(llm, schema: type[T], system: str, user: str, *, settings: Settings,
                    validate: Callable[[T], None] | None = None) -> T
```
- Behaviour: before calling, if `estimate_tokens(system + user) > settings.num_ctx - settings.output_reserve_tokens` → `PromptTooLongError`. Bind with `llm.with_structured_output(schema, method="json_schema", include_raw=True)`, then invoke `[SystemMessage(system), HumanMessage(user)]`. Failure = `parsing_error` set, `parsed is None`, or `validate` raising `InvalidOutput`. On the first failure, re-invoke once with an extra `HumanMessage` (`"Your previous output was invalid: <error>. Return only JSON matching the schema."`). On a second failure → `LLMOutputError(schema.__name__, str(err), raw.content)`. `httpx.ConnectError` / `ConnectionError` → `OllamaUnavailableError` immediately (no retry).
- `tests/fakes.py: ScriptedLLM(responses: list)`. Each item is a `BaseModel` (→ parsed OK), `("bad", "raw text")` (→ `parsing_error`), or an `Exception` (raised). It records `bindings` (schema, method, include_raw) and `calls` (message lists).

- [ ] **Step 1: Failing tests:** `test_make_llm_sets_context_and_determinism` (`llm.num_ctx == 8192`, `llm.temperature == 0`, `llm.seed == 42`, `llm.model == "llama3"`); `test_structured_call_uses_json_schema_method` (`fake.bindings[0] == (SectionReview, "json_schema", True)`); `test_structured_call_returns_parsed`; `test_structured_call_retries_once_then_succeeds` (bad then good → returns good; `len(fake.calls) == 2`, and the second call's last message contains "previous output was invalid"); `test_structured_call_retries_once_then_raises` (bad, bad → `LLMOutputError`; exactly 2 calls); `test_validation_failure_triggers_retry`; `test_prompt_too_long_is_refused_before_call` (40 000-char user → `PromptTooLongError`, `fake.calls == []`); `test_connection_error_is_not_retried` (→ `OllamaUnavailableError`, 1 call); `test_check_ollama_down` (monkeypatch `requests.get` to raise `ConnectionError` → message contains `ollama serve`); `test_check_ollama_model_missing` (tags without llama3 → message contains `ollama pull llama3`).
- [ ] **Step 2:** `python -m pytest tests/llm/test_client.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/llm tests/llm tests/fakes.py; git commit -m "feat(llm): structured_call with json_schema output, one retry, context guard"`

### Task A8: Deterministic checks + scoring

**Files:** Create `src/scoring/__init__.py`, `src/scoring/score.py`, `src/scoring/deterministic.py`; Test `tests/scoring/test_score.py`, `tests/scoring/test_deterministic.py`

**Interfaces:**
- Consumes: `ChecklistItem`, `ParsedPaper`, `CheckVerdict`.
- Produces:
```python
Verdict = Literal["pass", "fail", "not_applicable", "unverified"]
class CheckResult(BaseModel):
    check_id: str; category: str; weight: int; method: Literal["deterministic", "llm"]
    verdict: Verdict; rationale: str
    evidence_quote: str = ""; evidence_section: str | None = None
    guideline_chunk_id: str
class CategoryScore(BaseModel):
    score: float | None; passed: int; failed: int; passed_weight: int; applicable_weight: int
class ScoreReport(BaseModel):
    overall: CategoryScore; by_category: dict[str, CategoryScore]
    unverified: list[str]; not_applicable: list[str]
def compute_score(results: list[CheckResult]) -> ScoreReport
def merge_llm_verdicts(item: ChecklistItem, venue: str, verdicts: list[tuple[str, CheckVerdict]],
                       failed_sections: list[str] = ()) -> CheckResult
def run_deterministic(item: ChecklistItem, paper: ParsedPaper, venue: str) -> CheckResult
```
- `score = round(100 * passed_weight / applicable_weight, 1)`; `None` when `applicable_weight == 0`.
- `merge_llm_verdicts`: the tuple's `str` is the section label. Use the merge rule from the Design. When the list is empty: `unverified` with rationale `"no matching section found in paper"`, or, if `failed_sections` is non-empty, `"LLM output invalid for: <labels>"`. Evidence comes from the deciding verdict. `guideline_chunk_id` is the deciding verdict's chunk id.
- Deterministic kinds: `section_present{section}` (pass if any section has that canonical name and ≥ 30 words); `section_absent{section}` (pass if no section has that canonical name; on fail the rationale names the heading found, e.g. `"found section 'Acknowledgments'"`); `abstract_max_words{max_words}` (n/a when there's no abstract, so that it isn't double-penalised; abstract presence is its own `section_present` check); `front_matter_label{pattern}` (case-insensitive regex in `front_matter` + `abstract` + first 4000 chars); `min_references{min}`. `guideline_chunk_id = f"{venue}:{item.id}"`. Rationale states the measured value (e.g. `"abstract has 287 words; limit 250"`).

- [ ] **Step 1: Failing tests:**
```python
def test_compute_score_weighted_excludes_na_and_unverified():
    r = [res("A", "pass", 3), res("B", "pass", 1), res("C", "fail", 2), res("D", "not_applicable", 3), res("E", "unverified", 1)]
    s = compute_score(r)
    assert s.overall.score == 66.7 and s.overall.passed_weight == 4 and s.overall.applicable_weight == 6
    assert s.unverified == ["E"] and s.not_applicable == ["D"]
def test_compute_score_none_when_nothing_applicable(): ...
```
plus `test_by_category_scores`, `test_merge_llm_verdicts_across_parts` (part1 fail + part2 pass → pass, evidence from part2), `test_merge_all_fail`, `test_merge_empty_is_unverified`, `test_merge_failed_sections_rationale`, and for deterministic: `test_section_present_pass_and_fail`, `test_section_absent_pass_and_fail` (fail rationale contains the found heading), `test_abstract_max_words_reports_count`, `test_front_matter_label_index_terms`, `test_min_references`.
- [ ] **Step 2:** `python -m pytest tests/scoring -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/scoring tests/scoring; git commit -m "feat(scoring): deterministic checks and traceable weighted score"`

### Task A9: Prompts

**Files:** Create `src/llm/prompts.py`; Test `tests/llm/test_prompts.py`

**Interfaces:**
- Consumes: `Section`, `RetrievedPassage`, `ChecklistItem`.
- Produces:
```python
def render_passages(passages: list[RetrievedPassage]) -> str        # lines: "[<chunk_id>] (<citation>) <text>"
def review_messages(section: Section, passages: list[RetrievedPassage], venue: str) -> tuple[str, str]
def compliance_messages(section: Section, checks: list[ChecklistItem], passages: list[RetrievedPassage], venue: str) -> tuple[str, str]
```
- Constraints the wording must express: quote the paper verbatim (≤ 300 chars); cite only the bracketed chunk ids shown; return one verdict per listed check id; use `not_applicable` only when the rule cannot apply to this section; do not output scores. The user message contains only this section's text, never other sections.

- [ ] **Step 1: Failing tests:** `test_review_prompt_contains_only_this_section` (two sections; the prompt for A contains A's text and not B's); `test_prompts_list_every_chunk_id_and_check_id`; `test_compliance_prompt_has_no_score_request` (`"score"` not in the system text, case-insensitive); `test_typical_prompt_fits_budget` (2500-token section + 4 passages + 8 checks → `estimate_tokens(system+user) <= 8192 - 1024`).
- [ ] **Step 2:** `python -m pytest tests/llm/test_prompts.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/llm/prompts.py tests/llm/test_prompts.py; git commit -m "feat(llm): section review and compliance prompts"`

### Task A10: Graph state, deps, section worker

**Files:** Create `src/graph/__init__.py`, `src/graph/state.py`, `src/graph/deps.py`, `src/graph/section_worker.py`; Test `tests/graph/test_section_worker.py`, `tests/conftest.py` (shared fixtures)

**Interfaces:**
- Consumes: A3–A9.
- Produces:
```python
class NodeTiming(BaseModel): node: str; label: str; seconds: float
class SectionTask(TypedDict): section: Section; venue: str
class SectionOutcome(BaseModel):
    section: Section; passages: list[RetrievedPassage]
    review: SectionReview | None; verdicts: list[CheckVerdict]; errors: list[str]
class ReviewState(TypedDict, total=False):
    file_path: str; venue: str
    paper: ParsedPaper
    section_parts: list[Section]
    outcomes: Annotated[list[SectionOutcome], operator.add]
    check_results: list[CheckResult]
    score: ScoreReport
    report_markdown: str; report_json: dict
    timings: Annotated[list[NodeTiming], operator.add]
@dataclass
class GraphDeps:
    settings: Settings; llm: Any
    store_for: Callable[[str], GuidelineStore]
    checklist_for: Callable[[str], Checklist]
def checks_for_section(checklist: Checklist, section: Section) -> list[ChecklistItem]   # llm items whose applies_to has section.name
def retrieve_guidelines(section: Section, store: GuidelineStore, k: int) -> list[RetrievedPassage]   # query = title + first 1500 chars
def review_section_text(section, passages, venue, deps) -> SectionReview
def judge_section_checks(section, checks, passages, venue, deps) -> ComplianceVerdicts | None   # None and no LLM call if checks == []
def review_section_node(task: SectionTask, deps: GraphDeps) -> dict   # {"outcomes": [SectionOutcome], "timings": [NodeTiming]}
```
- In `judge_section_checks`, `allowed_chunk_ids` = retrieved ids ∪ `{f"{venue}:{c.id}" for c in checks}`, and those checks' own chunks (via `store.get`) are appended to the passages shown, so every check's rule is citable.
- `review_section_node` emits `get_stream_writer()({"node": "review_section", "section": label, "status": "retrieving" | "reviewing" | "checking"})`. It catches `LLMOutputError` and `PromptTooLongError` per call into `errors` and continues. `OllamaUnavailableError` propagates.
- `tests/conftest.py` fixtures: `settings` (tmp dirs), `fixture_checklist`, `hash_store` (built from the fixture checklist with `HashEmbedder` in `tmp_path`), `sample_paper` (a ParsedPaper with abstract/methods/limitations/references), `make_deps(responses)` (→ `GraphDeps` with `ScriptedLLM`).

- [ ] **Step 1: Failing tests:** `test_checks_for_section_filters_llm_and_scope`; `test_retrieve_returns_k_sorted`; `test_judge_skips_llm_when_no_checks` (`fake.calls == []`); `test_review_section_node_happy_path` (scripted SectionReview + ComplianceVerdicts with real quotes → 1 outcome, no errors, `timings[0].node == "review_section"`); `test_review_section_node_records_error_and_continues` (two bad responses for compliance → `errors` has 1 entry mentioning `ComplianceVerdicts`, the review is still present); `test_ollama_down_propagates`.
- [ ] **Step 2:** `python -m pytest tests/graph -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/graph tests/graph tests/conftest.py; git commit -m "feat(graph): state, deps and per-section review worker"`

### Task A11: Top-level nodes + report rendering

**Files:** Create `src/graph/nodes.py`, `src/report.py`; Test `tests/graph/test_nodes.py`, `tests/test_report.py`

**Interfaces:**
- Produces:
```python
def timed(node: str): ...   # decorator: appends NodeTiming(node, node, seconds) to the returned dict's "timings"
def parse_node(state: ReviewState, deps: GraphDeps) -> dict              # {"paper": parse_paper(Path(file_path))}
def split_node(state: ReviewState, deps: GraphDeps) -> dict              # {"section_parts": fit_to_budget(sections minus references ONLY, budget)}  # acknowledgments stay reviewable (owner, 2026-11-29)
def route_sections(state: ReviewState) -> list[Send] | str               # [Send("review_section", {"section": s, "venue": v})], or "compliance" if no parts
def compliance_node(state: ReviewState, deps: GraphDeps) -> dict         # {"check_results": [...]} in checklist order
def aggregate_node(state: ReviewState, deps: GraphDeps) -> dict          # {"score": compute_score(check_results)}
def report_node(state: ReviewState, deps: GraphDeps) -> dict             # {"report_markdown", "report_json"}
def render_markdown(state: ReviewState, checklist: Checklist, store: GuidelineStore, settings: Settings) -> str
def report_to_json(state: ReviewState, checklist: Checklist, store: GuidelineStore, settings: Settings) -> dict
```
- `compliance_node` runs every deterministic item. For every llm item it collects `(outcome.section.label, verdict)` from outcomes whose section name is in `applies_to`, and passes the labels of outcomes with errors as `failed_sections` → `merge_llm_verdicts`.
- Report (Markdown) contents, built from state only:
  1. A disclaimer line ("Automated review by local llama3; verdicts can be wrong. Every point below links to its check and guideline source."). For venue `arr`, also the line "ARR checks assume an anonymized review version; camera-ready papers will fail anonymity checks by design." (owner, 2026-11-29; test `test_report_arr_header_has_anonymity_note`).
  2. Venue, model, file name.
  3. Overall + per-category score with `passed_weight/applicable_weight` and check counts.
  4. A check table: id, rule, verdict, method, evidence quote + section, guideline citation `source_file § section`.
  5. Unverified and n/a lists.
  6. Per-section comments, each with its quote and citation when present.
  7. Reference count, plus the extracted list collapsed.
  8. Timings table.
  9. Index manifest (fingerprint, built_at).
- JSON contains the same data (Pydantic `model_dump`) plus `schema_version: 1`.

- [ ] **Step 1: Failing tests:** `test_split_node_drops_references_and_respects_budget`; `test_split_node_keeps_acknowledgments` (IEEE-ETHICS-02, ACM-ETHICS-03/05 read it); `test_route_sections_sends_one_per_part`; `test_route_sections_no_parts_goes_to_compliance`; `test_compliance_node_merges_and_runs_deterministic` (outcomes for 2 parts of methods → 1 merged result per llm check, plus deterministic results); `test_compliance_marks_unverified_on_errors`; `test_aggregate_matches_compute_score`; `test_report_every_failed_check_has_citation` (each fail row contains `" § "` and the chunk's `source_file`); `test_report_lists_unverified`; `test_report_has_no_numbers_not_in_state` (the score string in Markdown equals `state["score"].overall.score`); `test_report_json_roundtrip` (`json.dumps` succeeds; `schema_version == 1`).
- [ ] **Step 2:** `python -m pytest tests/graph/test_nodes.py tests/test_report.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add src/graph/nodes.py src/report.py tests/graph/test_nodes.py tests/test_report.py; git commit -m "feat(graph): parse/split/compliance/aggregate/report nodes and cited report"`

### Task A12: Build the graph + streaming

**Files:** Create `src/graph/build.py`; Test `tests/graph/test_build.py`

**Interfaces:**
- Produces:
```python
NODE_NAMES = ("parse", "split_sections", "review_section", "compliance", "aggregate", "report")
def build_graph(deps: GraphDeps) -> CompiledStateGraph
def stream_review(graph, file_path: str, venue: str) -> Iterator[dict]
    # graph.stream({"file_path":..., "venue":...}, config={"max_concurrency": 1},
    #              stream_mode=["updates", "custom"], version="v2")
def run_review(graph, file_path: str, venue: str) -> ReviewState   # consumes stream_review, then returns graph state (invoke with same config)
```
- Edges: `START → parse → split_sections`, `add_conditional_edges("split_sections", route_sections, ["review_section", "compliance"])`, `review_section → compliance → aggregate → report → END`. Nodes are bound to deps with `functools.partial`.

- [ ] **Step 1: Failing tests** (fixture paper written as `.md` in `tmp_path`; `ScriptedLLM` scripted for every section call): `test_graph_has_expected_nodes` (`set(NODE_NAMES) <= set(graph.get_graph().nodes)`); `test_end_to_end_with_fakes` (final state has `report_markdown`, `score`, one outcome per part); `test_stream_emits_update_per_section_and_custom_status` (count of `updates` chunks for `review_section` == number of parts; ≥1 `custom` chunk); `test_max_concurrency_one_runs_sections_sequentially` (ScriptedLLM records call order: the review/compliance pairs are not interleaved); `test_no_sleep_in_src` (walk `src/**/*.py` and assert `"time.sleep"` is absent).
- [ ] **Step 2:** `python -m pytest tests/graph/test_build.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS. (`test_no_sleep_in_src` will FAIL until C3 deletes the old code: mark it `@pytest.mark.xfail(strict=True, reason="old app removed in C3")` now, and remove the mark in C3.)
- [ ] **Step 5:** `git add src/graph/build.py tests/graph/test_build.py; git commit -m "feat(graph): StateGraph with Send fan-out, sequential execution, v2 streaming"`

### Task A13: CLI

**Files:** Create `src/cli.py`; Test `tests/test_cli.py`

**Interfaces:**
- Produces: `main(argv: list[str] | None = None) -> int` and `default_deps(settings) -> GraphDeps` (real `make_llm`, `MiniLMEmbedder`, `GuidelineStore.load(..., expected_fingerprint=corpus_fingerprint(load_corpus(...)))`, `load_checklist`).
  - `python -m src.cli review PATH --venue {ieee,acm,arr} [--out-md FILE] [--out-json FILE]`: runs `check_ollama`, then streams, printing `[  12.3s] review_section  Methods (part 1/2)  done` lines. It prints the score and timings, then writes the outputs.
  - `python -m src.cli doctor`: Ollama/model status, per-venue index present/fresh/stale, torch device.
  - Exit codes: 0 ok; 2 bad input (`ExtractionError`, missing file); 3 `OllamaUnavailableError`; 4 `IndexMissingError`/`StaleIndexError`. Each prints one actionable line to stderr, with no traceback.

- [ ] **Step 1: Failing tests** (monkeypatch `default_deps` and `check_ollama`): `test_cli_review_writes_outputs` (exit 0, both files exist, stdout contains `review_section`); `test_cli_exit_code_when_ollama_down` (3, stderr contains `ollama serve`); `test_cli_exit_code_stale_index` (4, stderr contains `build_index.py`); `test_cli_exit_code_no_text` (2); `test_cli_rejects_unknown_venue` (argparse exits with 2).
- [ ] **Step 2:** `python -m pytest tests/test_cli.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS. Commit: `git add src/cli.py tests/test_cli.py; git commit -m "feat(cli): review and doctor commands with real stream progress"`.

### Task A14: Phase A checkpoint (real run on the owner's laptop)

- [ ] **Step 1:** `python -m pytest -m "not ollama" -q` → all pass (1 xfail).
- [ ] **Step 2:** `ollama serve` running in another window; `python -m src.cli doctor` → Ollama OK, llama3 present, 3 indexes fresh.
- [ ] **Step 3:** Owner picks one paper they may use (own, or arXiv CC-BY):
  `python -m src.cli review "<path>.pdf" --venue arr --out-md report.md --out-json report.json`
  Expected: progress lines per node/section, a final score, `report.md` with cited checks. Record the total and per-node seconds from the printed timings table. These are the only timing numbers that may appear in the README later (with "measured on i7-12700H / RTX 3050 4 GB, 1 paper").
- [ ] **Step 4:** If any prompt was refused or a section erred, open an issue note in the plan's Risks section and decide with the owner (e.g. lower `section_token_budget`). Don't commit `report.*` (add `report.md`/`report.json` to `.gitignore` if needed, and commit that).

---

# Phase B: Tests + eval (CV tracker task 7)

Phase B is done when `pytest -m ollama` passes against the real model, and `python -m eval.run_eval` runs on the owner's papers and writes a results JSON (or refuses clearly if `expected_issues.yaml` is still empty).

### Task B1: Real-model integration test

**Files:** Create `tests/integration/__init__.py`, `tests/integration/test_ollama_e2e.py`, `tests/fixtures/mini_paper.md`

**Interfaces:**
- Consumes: `build_graph`, `run_review`, `check_ollama`, `MiniLMEmbedder`, `build_index`, `load_corpus`.

- [ ] **Step 1: Write `tests/fixtures/mini_paper.md`:** a ~700-word synthetic paper written for testing (front matter, Abstract, 1 Introduction, 2 Method, 3 Experiments, Limitations, References with 3 entries), with a header comment saying it is synthetic test input.
- [ ] **Step 2: Write the test**, marked `@pytest.mark.ollama`. A module-level fixture calls `check_ollama(load_settings())` and `pytest.skip(str(e))` on `OllamaUnavailableError`. It builds a real ARR index in `tmp_path` with `MiniLMEmbedder`, then runs the graph on the mini paper with the real `make_llm`. Assertions (structure only, never specific findings):
```python
assert state["report_markdown"]
assert {r.verdict for r in state["check_results"]} <= {"pass", "fail", "not_applicable", "unverified"}
assert compute_score(state["check_results"]) == state["score"]
assert any(o.review is not None for o in state["outcomes"])
for r in state["check_results"]:
    if r.method == "llm" and r.verdict == "pass":
        assert quote_in_text(r.evidence_quote, mini_paper_text)
```
It prints the timings table (visible with `-s`).
- [ ] **Step 3:** With Ollama stopped: `python -m pytest -m ollama -v` → `SKIPPED (Ollama is not running...)`.
- [ ] **Step 4:** With Ollama running: `python -m pytest -m ollama -v -s` → PASS, and timings printed.
- [ ] **Step 5:** `git add tests/integration tests/fixtures/mini_paper.md; git commit -m "test: real llama3 end-to-end test, skipped when Ollama is down"`

### Task B2: Eval matching

**Files:** Create `eval/__init__.py`, `eval/matching.py`; Test `tests/eval/__init__.py`, `tests/eval/test_matching.py`

**Interfaces:**
- Consumes: the report JSON shape from A11.
- Produces:
```python
class ExpectedIssue(BaseModel):
    id: str; check_id: str | None = None; section: str | None = None
    keywords: list[str] = []; note: str = ""
    # validator: exactly one of (check_id) or (section and non-empty keywords)
class PaperExpectation(BaseModel): file: str; venue: Literal["ieee", "acm", "arr"]; expected_issues: list[ExpectedIssue]
class ExpectedFile(BaseModel): papers: list[PaperExpectation]
class RaisedIssue(BaseModel): kind: Literal["check", "comment"]; ref: str; section: str | None; text: str
class PaperEvalResult(BaseModel): file: str; found: list[str]; missed: list[str]; extra: list[RaisedIssue]
def raised_issues(report_json: dict) -> list[RaisedIssue]       # failed checks + "weakness" comments
def match_paper(exp: PaperExpectation, raised: list[RaisedIssue]) -> PaperEvalResult
```

- [ ] **Step 1: Failing tests.** All expected/raised data is synthetic and lives inside the test file only: `test_check_id_match`; `test_keyword_match_requires_section_and_all_keywords`; `test_keyword_match_case_insensitive`; `test_unmatched_raised_counted_as_extra`; `test_one_raised_issue_can_satisfy_two_expectations` (both found, not extra); `test_expected_issue_requires_check_id_or_keywords`.
- [ ] **Step 2:** `python -m pytest tests/eval -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add eval tests/eval; git commit -m "feat(eval): expected-vs-raised issue matching"`

### Task B3: Eval runner + templates

**Files:** Create `eval/run_eval.py`, `eval/expected_issues.yaml`, `eval/papers/SOURCES.md`, `eval/results/.gitkeep`; Test `tests/eval/test_run_eval.py`

**Interfaces:**
- Produces: `main(argv=None, review_fn: Callable[[str, str], dict] | None = None) -> int`. `review_fn(file, venue)` returns report JSON. The default builds real deps and calls `run_review`.
  - `python -m eval.run_eval [--expected eval/expected_issues.yaml] [--papers-dir eval/papers] [--out-dir eval/results]` (run from the repo root; no `sys.path` change in the script)
  - Empty `papers` → stderr `"eval/expected_issues.yaml has no papers yet. The owner writes it by hand; nothing was run."`, exit 2. Missing paper file → exit 2 naming it.
  - Writes `eval/results/<YYYY-MM-DD>T<HHMM>_<model>.json` (run start time; never overwrites: a same-minute rerun gets `_2`, `_3`, …): `{"date","started_at","git_commit","model","settings","n_papers","papers":[PaperEvalResult...],"totals":{"expected","found","missed","extra"}}`, and prints a per-paper table: `file | expected | found | missed | extra`.
- `eval/expected_issues.yaml` content is exactly a header comment ("Written by hand by the repository owner. Tools must never fill this in."), a commented-out example entry showing both match styles, and `papers: []`.
- `eval/papers/SOURCES.md`: the table header `| file | title | source URL | licence | why allowed |` with no rows, and a note that unpublished own papers go in the gitignored `eval/papers/private/`.

- [ ] **Step 1: Failing tests** (`tmp_path` files, a fake `review_fn`): `test_refuses_empty_expected_file` (exit 2, no results file written); `test_missing_paper_file_exit_2`; `test_writes_results_json_with_n_papers` (one synthetic paper → `n_papers == 1`, totals add up).
- [ ] **Step 2:** `python -m pytest tests/eval/test_run_eval.py -v` → FAIL.
- [ ] **Step 3:** Implement and write the templates.
- [ ] **Step 4:** → PASS; also `python -m eval.run_eval` → exit 2 with the "no papers yet" message.
- [ ] **Step 5:** `git add eval tests/eval; git commit -m "feat(eval): eval runner and empty owner-written templates"`

### Task B4: OWNER ONLY: choose papers, write expected issues, run eval

The implementer must not do any part of this task.
- [ ] Owner adds 3–5 papers to `eval/papers/` (CC-BY or own; unpublished → `eval/papers/private/`) and fills in `SOURCES.md`.
- [ ] Owner writes `eval/expected_issues.yaml`.
- [ ] Owner runs `python -m eval.run_eval` with Ollama running, then commits `eval/expected_issues.yaml`, `eval/papers/SOURCES.md`, licence-permitted PDFs, and `eval/results/*.json`.

---

# Phase C: UI, cleanup, README, Mermaid, demo (CV tracker task 8)

Phase C is done when `python run_app.py` opens the single app, a review shows live node progress and a cited report, all leftovers are gone, and the README's diagram and numbers are backed by tests and result files.

### Task C1: Progress adapter

**Files:** Create `src/ui/progress.py`; Test `tests/ui/__init__.py`, `tests/ui/test_progress.py`

**Interfaces:**
- Produces:
```python
class ProgressEvent(BaseModel):
    node: str; label: str; status: Literal["done", "info"]; elapsed_s: float
def to_progress_events(chunk: dict, started_at: float, now: float) -> list[ProgressEvent]
```
- A v2 `updates` chunk → one `done` event per node key (label = the section label for `review_section`, read from `outcomes[0].section.label`; otherwise the node name). A `custom` chunk → one `info` event with `label = f"{section}: {status}"`.

- [ ] **Step 1: Failing tests:** `test_updates_chunk_to_done_event`, `test_review_section_label_uses_section`, `test_custom_chunk_to_info_event`, `test_elapsed_computed`.
- [ ] **Step 2–4:** `python -m pytest tests/ui -v` FAIL → implement → PASS.
- [ ] **Step 5:** `git add src/ui/progress.py tests/ui; git commit -m "feat(ui): map graph stream chunks to progress events"`

### Task C2: The single Streamlit app

**Files:** Create `src/ui/app.py`; Modify `run_app.py`; Test `tests/ui/test_app.py`

**Interfaces:**
- Consumes: `default_deps`, `build_graph`, `stream_review`, `to_progress_events`, `check_ollama`, `GuidelineStore.load`.
- `app.py` starts with `sys.path.insert(0, str(Path(__file__).resolve().parents[2]))` so `streamlit run src/ui/app.py` can import `src.*`.
- Layout:
```
Sidebar: Ollama ●/○  llama3 ●/○  Index: IEEE fresh | ACM fresh | ARR stale → "run python scripts\build_index.py --venue arr"
Main:    [Venue ▼ IEEE / ACM / ARR]  [Upload PDF/DOCX/TXT/MD]  [Review]
         st.status("Reviewing…") ← one line per ProgressEvent, live
         Score: 72.5 (overall)  | formatting 80.0 | structure 66.7 | ethics_reproducibility —
         Checks table (id, verdict, evidence, guideline citation) · Unverified/N-A lists
         Section comments (expanders) · Download report.md / report.json
```
- The upload goes to a `NamedTemporaryFile(delete=False, suffix=<original suffix>)`, which is removed in `finally`. Errors map to `st.error` with the same one-line messages as the CLI.
- `run_app.py`: launches `src/ui/app.py`, uses `check_ollama` for its pre-check, warns (doesn't exit) when indexes are missing, and drops its hand-written dependency list in favour of `import src.config`.

- [ ] **Step 1: Failing tests** using `streamlit.testing.v1.AppTest.from_file("src/ui/app.py")` with `check_ollama`/`GuidelineStore.load` monkeypatched: `test_app_renders_without_exception` (`not at.exception`); `test_venue_selector_has_three_venues` (options == `["IEEE", "ACM", "ARR"]`); `test_sidebar_shows_ollama_down_message` (`ollama serve` appears in the sidebar markdown/error text).
- [ ] **Step 2:** `python -m pytest tests/ui/test_app.py -v` → FAIL.
- [ ] **Step 3:** Implement `app.py` and update `run_app.py`.
- [ ] **Step 4:** → PASS. Manual: `python run_app.py`, review a paper, and watch one progress line per section appear while it runs (not all at the end).
- [ ] **Step 5:** `git add src/ui/app.py run_app.py tests/ui/test_app.py; git commit -m "feat(ui): single Streamlit app driven by LangGraph stream events"`

### Task C3: Deletions + dependency prune (owner approval gate)

**Files:** Delete everything in the Deletion list marked C3; Modify `requirements.txt`, `.gitignore`, `tests/graph/test_build.py`

- [ ] **Step 1: Owner re-confirms the C3 rows of the Deletion list.**
- [ ] **Step 2:** `git rm -r src/agents src/ingestion src/ui/streamlit_app.py src/ui/main_app.py src/ui/emergency_app.py src/ui/streamlit_app_clean.py src/ui/components.py src/utils data/guidelines/ieee_conference_guidelines.md SIMPLIFICATION_SUMMARY.md README_STREAMLIT.md`, then `Remove-Item analysis_metadata.db, src\ui\analysis_metadata.db, query -ErrorAction SilentlyContinue`. Update `src/ui/__init__.py` so it imports nothing deleted.
- [ ] **Step 3:** Confirm the to-be-removed packages are unused: `Get-ChildItem src,scripts,eval -Recurse -Filter *.py | Select-String "pdfplumber|matplotlib|seaborn|plotly|networkx|wordcloud|dotenv"; Select-String -Path run_app.py -Pattern "pdfplumber|matplotlib|seaborn|plotly|networkx|wordcloud|dotenv"` → no matches. Then remove them from `requirements.txt` and delete the `query` comment line in `.gitignore`.
- [ ] **Step 4:** Remove the `xfail` from `test_no_sleep_in_src`, then run `Get-ChildItem src -Recurse -Filter *.py | Select-String "time.sleep"` → no output.
- [ ] **Step 5:** `python -m pytest -m "not ollama" -q` → all pass, 0 xfail. `python run_app.py` still starts.
- [ ] **Step 6:** `git add -A; git status` (review the list) → `git commit -m "chore: remove old apps, keyword agents, fake sleeps, template outputs and unused deps"`

### Tasks C3d–C3f, C3a–C3c (added 2026-12-05, owner; run in this order before C4)

Owner-expanded CV tracker "Done when": Task 7 needs four graph patterns (planner, parallel workers, judge, failure handling); Task 8 needs a retrieval eval and a reranker with before/after numbers. Test-first, one commit per step, Decision log entries as before.

### Task C3d: Failure handling (retries, timeouts, fallback)

**Files:** Modify `src/config.py`, `src/llm/client.py`, `src/graph/deps.py`, `src/graph/section_worker.py`, `src/graph/state.py`, `src/graph/build.py`, `src/cli.py`, `src/report.py`; Test `tests/llm/test_client.py`, `tests/graph/test_failures.py`

- Settings: `llm_timeout_s` (seconds per Ollama request, on the ChatOllama httpx client via `client_kwargs={"timeout": ...}`), `llm_attempts` (primary-model attempts per section, default 2), `llm_retry_wait_s`, `fallback_model` (default `None`; `REVIEWER_FALLBACK_MODEL=qwen2.5:7b` turns it on).
- `structured_call` raises `LLMTimeoutError` on `httpx.TimeoutException` and `LLMConnectionError` (a subclass of `OllamaUnavailableError`) on a dropped connection. `is_transient(exc)` is true only for those two.
- `review_section` gets `RetryPolicy(max_attempts=llm_attempts + (1 if fallback_model else 0), retry_on=is_transient)`. The node reads `runtime.execution_info.node_attempt`: attempts after `llm_attempts` use the fallback model; on the last attempt a transient error marks the section failed (error recorded, every check of that section unverified with the reason) and the run continues.
- `SectionOutcome.model` records which model produced the section; the report names the fallback where it was used.
- Tests (fakes): a hung call (fake raises `httpx.ReadTimeout`) is retried and then succeeds; a connection drop on every attempt with no fallback → section failed, run completes, other sections reviewed; a primary that times out on every attempt with a fallback that answers → section reviewed by the fallback and the report says so; `make_llm` sets the timeout; `is_transient` rejects `LLMOutputError`.

### Task C3e: Rule-based planner + retrieval outside the LLM lock

**Files:** Modify `src/graph/nodes.py`, `src/graph/state.py`, `src/graph/section_worker.py`, `src/graph/build.py`, `src/ui/progress.py`, `src/report.py`; Test `tests/graph/test_nodes.py`, `tests/graph/test_build.py`, `tests/test_report.py`

- `split_sections` becomes `plan`: outputs `plan: list[SectionTask]` with `SectionTask(section, venue, check_ids)` (check ids from the checklist's `applies_to`). `route_sections` sends the plan's tasks; the worker judges exactly `check_ids`.
- The plan is streamed (a custom event listing each task and its checks) and shown in the report ("Review plan" table). README calls it a "rule-based planner".
- Retrieval moves out of `llm_lock`; `lock_wait` stays measured and reported. Test: with a slow fake LLM, one section's retrieval happens while another holds the lock.

### Task C3f: Deterministic judge (flags only)

**Files:** Create `src/graph/judge.py`; Modify `src/graph/build.py`, `src/graph/state.py`, `src/report.py`, `src/ui/app.py`/`view.py`; Test `tests/graph/test_judge.py`

- `judge` node between `compliance` and `aggregate`. No LLM call. Flags: cross-section contradictions (one check `pass` in one section, `fail` in another), duplicate weaknesses across sections (normalized text overlap), failed sections (review or compliance call failed, or fallback used).
- Flags go to `state["judge_flags"]`, the report and the app. The judge never changes the score (test: score identical with and without flags).

### Task C3a: Retrieval eval set + harness

**Files:** Create `eval/retrieval/questions.yaml`, `eval/retrieval/run_retrieval_eval.py`, `tests/eval/test_retrieval_eval.py`

- 30 queries, 10 per venue: ~20 plain questions + ~10 section excerpts from the four CC BY eval papers (the app queries with section text). Each lists every acceptable chunk id. AI-drafted from the chunks, no 3+-word run copied from the target chunk; **owner verifies; Claude never edits the file afterwards.** Wording: "AI-drafted from the guideline chunks, owner-verified. The drafter saw the chunks, so hit rates may be optimistic."
- Metrics: hit rate@1/@3/@4 (4 = app's `top_k`) and MRR, per venue and overall, with *n*. Results: `eval/results/retrieval_<YYYY-MM-DD>T<HHMM>_<label>.json`, never overwritten. Claude may run it (no LLM) only after the owner has verified the questions.

### Task C3b: Citation faithfulness sample

**Files:** Create `eval/retrieval/sample_citations.py`, `eval/retrieval/faithfulness.yaml`; Test `tests/eval/test_faithfulness.py`

- Seeded random sample of 30 (comment, cited guideline passage) pairs from `eval/results/2026-12-05T1311_llama3_reports/`. Owner labels each `supports` / `partly` / `does_not_support`; Claude never edits the labels afterwards. Summary counts with n=30. (The validator already guarantees cited ids were shown to the model, so "citation exists" is 100% by construction and is not reported as faithfulness.)

### Task C3c: Cross-encoder reranker, before/after

**Files:** Create `src/rag/reranker.py`; Modify `src/config.py`, `src/rag/store.py`, `src/cli.py`, `eval/retrieval/run_retrieval_eval.py`; Test `tests/rag/test_reranker.py`

- Confirm the exact Hugging Face id (`cross-encoder/ms-marco-MiniLM-L6-v2` vs `-L-6-`). `GuidelineStore.search` takes FAISS top-`rerank_candidates` (20), reranks with the cross-encoder on CPU, returns `top_k`. `reranker_model=None` turns it off.
- Before/after on the same 30 queries → two results files. Measure rerank time per query. The effect on the paper eval is not measured unless the owner re-runs `python -m eval.run_eval`; the README says so.

### Task C4: Mermaid export + honest README (done 2026-12-06)

**Files:** Create `scripts/export_mermaid.py`, `docs/graph.mmd`; Modify `README.md`; Test `tests/test_readme.py`

**Interfaces:**
- `scripts/export_mermaid.py` builds the graph with dummy deps (no Ollama, no index) and writes `graph.get_graph().draw_mermaid()` to `docs/graph.mmd`.

- [ ] **Step 1: Failing tests:** `test_graph_mmd_is_current` (re-generate in memory; equals the `docs/graph.mmd` content); `test_readme_embeds_current_mermaid` (README contains the `docs/graph.mmd` text inside a ```` ```mermaid ```` block); `test_readme_eval_section_backed_by_results` (if `eval/results/*.json` is empty → README contains "Not yet measured"; else README names the newest results file and its `n_papers`); `test_readme_has_no_banned_claims` (no "GPT", "OpenAI", "API key", "state-of-the-art", "accurate" in README); `test_readme_states_quote_limitation` (the Limitations section contains "checks that a quote exists in the paper, not that it supports the verdict").
- [ ] **Step 2:** `python -m pytest tests/test_readme.py -v` → FAIL.
- [ ] **Step 3:** Run `python scripts\export_mermaid.py`, then rewrite `README.md` with these sections:
  1. **What it does**, one paragraph, factual.
  2. **How it works**: the Mermaid block and a node-by-node table (what each node does, which make LLM calls).
  3. **Guideline corpus**: three venues, paraphrased checklists AI-drafted and owner-reviewed, the ARR note "ARR checks assume an anonymized review version; camera-ready papers will fail anonymity checks by design.", how to add official docs with `guideline_sources.py` / `build_index.py`, the copyright note.
  4. **Scoring**: the formula, and that `n/a` and `unverified` are excluded.
  5. **Run on Windows**: install Ollama, `ollama pull llama3`, create the venv, install CPU torch first, then `pip install -r requirements.txt`, `python scripts\build_index.py --venue all`, `python run_app.py` or `python -m src.cli review ...`, `python -m src.cli doctor`, the install size/time measured in Task 0.
  6. **Tests**: `pytest -m "not ollama"` and `pytest -m ollama`.
  7. **Evaluation**: numbers only from `eval/results/<file>.json` with *n*, or "Not yet measured". Use the four-run table and note from the decision-log entry "Phase B finished; no more tuning". Also the retrieval eval (baseline and reranker, per kind, with the questions note) and the citation-faithfulness counts per model, with the owner's wording: first-pass labels were suggested by Claude in the chat app, blind to the model, and the owner reviewed each one.
  8. **Performance**: only the Task A14 / B1 measured timings, with hardware and *n*.
  9. **Limitations**: no OCR; heading detection heuristics; page limits not checked; llama3 8B verdicts can be wrong; **quote verification checks that a quote exists in the paper, not that it supports the verdict**; small corpus; English only; one venue per run; ARR AI-use disclosure is not checkable from the review version (Risks #10). Also (owner, 2026-12-05), verbatim: "The ARR corpus copy of the Responsible NLP checklist omits the guidance text under D1–D5 (only the questions were saved), so annotator-related retrieval has a single matching chunk (affects arr-q07)."
  10. **Licence / credits.**
- [ ] **Step 4:** → PASS.
- [ ] **Step 5:** `git add scripts/export_mermaid.py docs/graph.mmd README.md tests/test_readme.py; git commit -m "docs: honest README with generated Mermaid graph"`

### Task C5: Demo + final verification

- [ ] **Step 1:** Owner captures `docs/img/demo.png` (the app mid-review, progress visible) and optionally `docs/img/report.png`, then links them in the README. Commit: `docs: add demo screenshots`.
- [ ] **Step 2: Final checks, all must hold:**
```powershell
python -m pytest -m "not ollama" -q          # all pass
python -m pytest -m ollama -v               # pass (Ollama up) or skip (down)
python -m src.cli doctor                    # all green
Get-ChildItem src -Recurse -Filter *.py | Select-String "time.sleep"   # no output
git status                                  # clean
git log --oneline main..HEAD                # one commit per step
```
- [ ] **Step 3:** Stop. Do not push. Hand over to the owner for merge (superpowers:finishing-a-development-branch).

### Task C6 (stretch): Compare the paper against all three venues

**Files:** Create `src/compare.py`; Modify `src/cli.py`, `src/ui/app.py`; Test `tests/test_compare.py`

**Interfaces:**
- Produces: `compare_venues(graph, file_path: str, venues: Sequence[str] = VENUES) -> list[VenueRow]`, with `VenueRow(venue, overall: float | None, passed: int, failed: int, unverified: int)`. It runs the graph once per venue. The report labels it "how the paper fares under each venue's rules, not which venue fits the topic". CLI: `python -m src.cli compare PATH`. UI: a "Compare all venues" checkbox.
- [ ] Only start this if the A14 timing shows that one run takes under ~10 minutes. TDD as above (`test_compare_runs_each_venue_once`, `test_compare_rows_match_individual_scores`), then commit `feat: optional three-venue comparison table`.

---

## Decision log

Dated entries for changes approved by the owner after the plan was written. Newest last.

- **2026-11-29 · A14 fix 1: normalize cited chunk ids.** If a cited `guideline_chunk_id` is missing only the `"<venue>:"` prefix and the prefixed id is in the allowed set, the prefix is added deterministically (`normalize_chunk_id`). Applies to review comments and check verdicts, before validation. An id with a wrong venue, or whose prefixed form is not allowed, is left unchanged and still fails validation. *Why:* llama3 often wrote `ARR-REPRO-05` for `arr:ARR-REPRO-05`, which cost a retry or an unverified check for a citation that was unambiguous.

- **2026-11-29 · A14 fix 2: per-verdict validation.** Each `CheckVerdict` is validated on its own (`split_verdicts`). An invalid verdict (pass without a verified quote, a quote not in the section, an unknown chunk id, a duplicate) makes only that check `unverified` for that section, with the reason in `SectionOutcome.invalid_checks` and in the check's rationale ("LLM output invalid for: <section> (<reason>)"). Check ids missing from the answer are unverified for those ids only, and ids the model wasn't asked about are ignored. The one retry happens only when the output is unparseable or no verdict at all is usable. A whole-call failure marks every check in that call invalid. The score still uses only validated verdicts. *Why:* before this, one bad verdict threw away the whole answer for a section and spent a retry, so good verdicts were lost and calls were wasted.

- **2026-11-29 · A14 fix 3: batch compliance checks.** At most `Settings.max_checks_per_call = 4` checks per LLM call; larger sets are split in checklist order (ARR: Methods 7 → 4+3, Experiments 8 → 4+4; IEEE/ACM never exceed 3 per section, so they are unchanged). Each batch is validated and retried on its own, and shows only its own checks' rule passages. A failed batch marks only its own checks unverified. *Why:* long multi-check prompts gave llama3 8B more chances to drop, duplicate or mix up verdicts, and one failure took down every check in the section.

- **2026-11-29 · A14 fix 4: timing that adds up.** A `review_section` step's `seconds` is measured only while it holds the LLM lock (guideline retrieval moved inside the lock, so nothing runs in parallel unmeasured). Time spent waiting for the lock is reported separately as `lock_wait` and is never added, because it overlaps another section's step. Each step also records `llm_calls` (requests actually sent, retries included) via a `CountingLLM` wrapper that `GraphDeps` applies. The CLI prints sum of steps + overhead (graph scheduling between steps) = wall clock, and writes the same numbers to `report.json["run"]` and a closing line in `report.md`. *Why:* the first A14 run printed section times summing to more than wall clock (with `max_concurrency=2` each section also counted its wait for the other section's lock), so its per-section numbers can't be quoted.

- **2026-11-29 · A14 fix 5: a stronger sequential-LLM test.** `RuleBasedLLM` counts calls in flight (`active`, `max_active`) and can wait briefly inside each call (`delay`, test code only; `src/` still has no sleeps). `test_llm_work_is_sequential_per_section` now asserts `max_active == 1` on a run with `max_concurrency=2`. A guard test removes `llm_lock` and asserts `max_active == 2`, which proves the probe can see overlap. *Why:* the old test only checked call order, which the lock could break without the test noticing when calls were instant.

- **2026-11-29 · A14 fix 6: README limitation on quote checks.** Added to Task C4's Limitations list, with a C4 test (`test_readme_states_quote_limitation`) so the README can't omit it: quote verification checks that a quote exists in the paper, not that it supports the verdict. (The ARR AI-disclosure limitation from Risks #10 was also added to that list, since it was only recorded under Risks.) *Why:* a "pass" with a verified quote looks stronger than it is; the quote can be real but irrelevant.

- **2026-11-29 · A14 checkpoint: before/after runs (model unchanged: llama3 via Ollama, temperature 0, seed 42, num_ctx 8192).** Same command both times: `python -m src.cli review "eval/papers/acl2023-short-1.pdf" --venue arr --out-md report.md --out-json report.json`. Hardware: i7-12700H / RTX 3050 4 GB, n = 1 paper, one run each. 18 ARR checks (5 deterministic, 13 LLM); 9 sections reviewed.

  | | Before (commit `2ac74d6`) | After (commit `07388e9`, fixes 1–6) |
  |---|---|---|
  | Wall clock | 761.6 s | 751.9 s (steps 751.6 s + overhead 0.2 s) |
  | LLM calls | 25 (counted from Ollama's `server.log`; no counter in code yet) | 27 (`CountingLLM`; Ollama's log agrees: 27) |
  | Passed / failed / unverified / n-a (all 18) | 5 / 2 / 11 / 0 | 4 / 2 / 12 / 0 |
  | of which LLM checks (13) | 1 / 1 / 11 / 0 | 0 / 1 / 12 / 0 |
  | Overall score | 68.8 (11/16 weighted points) | 64.3 (9/14 weighted points) |
  | Sections with a compliance error | 5 of 9 (one whole call each) | 6 of 9 (7 batch calls failed) |

  *Before-run* failure causes: pass without quote ×3, all ids missing ×1 (Experiments, 8 checks in one call), unprefixed chunk id ×1. Per-section times in the before run summed to more than wall clock (fix 4), so only its total is usable.
  *After-run* failure causes: of 7 failed batch calls, 6 were "pass verdict without a paper_quote" for every verdict, after the retry too; 1 was a bracketed id `[arr:ARR-REPRO-04]`, which fix 1 does not cover (it adds only a missing prefix). Per-verdict validation worked where it could: in Experiments, one batch had a partial answer, and the usable verdicts were kept (ARR-REPRO-06 and others were unverified only for that section).
  **Reading:** fixes 1–6 work mechanically (counts match Ollama, times add up, partial answers are kept), but they didn't raise the number of validated LLM verdicts on this paper. The dominant failure is now llama3 answering "pass" with an empty `paper_quote`. The score difference (68.8 → 64.3) comes from one LLM pass (11/16 → 9/14) and is within run-to-run noise for n = 1; the prompts changed (batching), so outputs differ even at temperature 0. Not acted on: see Risks #11.
  Defect found in fix 2 after the run (not yet fixed, so the measured code stays as measured): the "pass needs a quote" reason omits the check id, so the retry message says "a pass verdict needs a paper_quote" without naming the check. Raw files: the scratchpad copies were temporary; the numbers above are the record.
  An earlier run on 2026-11-29 13:41–13:52 IST (before the ACM trim, same code as "Before") also made 25 Ollama calls; its report was overwritten and is not used.

- **2026-11-29 · Risks #11 (a): name the check in the pass-without-quote reason.** The reason is now `verdict <ID>: a pass verdict needs a paper_quote showing the evidence`, like the other per-verdict reasons. The retry message (`structured_call` sends "Your previous output was invalid: …" with the full reason list) therefore names every check that passed without a quote. Owner decision 2026-11-29.

- **2026-11-29 · Risks #11 (c): strip brackets and whitespace from cited ids.** `normalize_chunk_id` first strips surrounding whitespace and square brackets (the prompt shows ids as `[arr:x#1]`, and llama3 copied the brackets once: `[arr:ARR-REPRO-04]`), then applies the missing-prefix rule from fix 1. A cleaned id that still isn't allowed stays invalid. Owner decision 2026-11-29.

- **2026-11-29 · Quote matching hardened for PDF text.** Before: `_norm` collapsed whitespace, case-folded, and mapped only curly quotes and en/em dashes. It did not join line-end hyphenation, remove soft hyphens, or unify other dashes. Now both sides go through NFKC (ligatures such as `ﬃ`, non-breaking spaces), soft-hyphen removal, a wider quote/dash map (incl. U+2010/2011 hyphens and U+2212 minus), case-folding and whitespace collapse. A hyphen followed by a line break/space between letters is tried both ways (joined: `tokeni-\nzation` → `tokenization`; kept: `state-of-\nthe-art` → `state-of-the-art`), alongside the unjoined text. 16 synthetic PDF-style cases are in `tests/llm/test_quote_matching.py` (11 must match, 5 must not); 7 of the 11 failed before the change. Owner request 2026-11-29. *Note:* this can only make more quotes match, so fewer verdicts are rejected for a quote that really is in the paper; it does not make a quote support a verdict (README limitation, fix 6).

- **2026-11-29 · Risks #11 (b): quote before verdict, plus one synthetic example.** `CheckVerdict` field order is now `check_id, paper_quote, verdict, guideline_chunk_id, rationale`. The LLM field is `paper_quote` (`evidence_quote` is its name in the report); there is no section field in the LLM schema, because each call covers one known section. **Finding:** a one-call probe against llama3 showed that Ollama emits *required* fields first and optional ones last, so with `paper_quote` optional (default `""`) the real output order was `check_id, verdict, guideline_chunk_id, rationale, paper_quote`, whatever the schema order. `paper_quote` is therefore now required (the model sends `""` when it has no quote). A second probe gave `check_id, paper_quote, verdict, guideline_chunk_id, rationale`. The compliance system prompt adds "For each check, find the quote first; if you cannot quote supporting text, the verdict is fail or not_applicable, never pass." and one short made-up example (training-settings text, ids `EX-01`/`EX-02`, one pass with a quote and one fail with `""`), placed in the system prompt so it never mixes with the section text. Tests pin the schema/required order and the prompt text. Owner decision 2026-11-29; (d) one check per call: not now.

- **2026-11-29 · A14 run 3 (after Risks #11 a/b/c + quote matching; model still llama3).** Same command, same paper, commit `6fb1bda`, n = 1, i7-12700H / RTX 3050 4 GB.

  | | Run 1: before (`2ac74d6`) | Run 2: fixes 1–6 (`07388e9`) | Run 3: + Risks #11 a/b/c + quotes (`6fb1bda`) |
  |---|---|---|---|
  | Wall clock | 761.6 s | 751.9 s | 768.5 s (steps 768.3 + overhead 0.2) |
  | LLM calls | 25 (Ollama log) | 27 (counter = Ollama log) | 22 (counter = Ollama log) |
  | Pass / fail / unverified / n-a (18) | 5 / 2 / 11 / 0 | 4 / 2 / 12 / 0 | 9 / 3 / 5 / 1 |
  | LLM checks only (13) | 1 / 1 / 11 / 0 | 0 / 1 / 12 / 0 | 5 / 2 / 5 / 1 |
  | Overall score | 68.8 (11/16) | 64.3 (9/14) | 75.0 (18/24) |
  | Compliance call failures | 5 whole-section | 7 batch calls | 0 (all rejections per verdict) |

  Unverified LLM checks went from 12/13 to 5/13 (not more than half), so the conditional llama3.1:8b comparison run was **not** done (owner's rule). No whole call failed. All 5 rejections were per verdict, for a quote not found in the section. Diagnosis against the full parsed paper: 3 of 5 rejected "quotes" are the checklist rule text copied back (ARR-REPRO-03/04/05), and 2 appear nowhere in the paper (ARR-ANON-03, ARR-REPRO-06; likely paraphrases). No pass-without-quote rejections remained. **Caution on the 5 LLM passes:** quotes are verified to exist, not to support the verdict (fix 6). At least one is weak: ARR-REPRO-01 (credit datasets/code with versions) passed on a quote describing tokenization notation. The higher score is partly more resolved checks, not proven correctness. That is what the B4 eval must measure.

- **2026-11-29 · Risks #11 status.** (a), (b), (c) and quote matching are done. (d) one check per call: not now (owner). Remaining failure modes on this paper: rule text quoted as evidence (3) and paraphrased quotes (2). Both are rejected correctly; no change proposed.

- **2026-11-29 · B1–B3 owner decisions: run the eval as a module; extras approved.** The eval runner is started only as `python -m eval.run_eval` from the repo root. The script no longer edits `sys.path` (it had a guarded line so `python eval\run_eval.py` could work). Tests: `test_runs_as_module_from_repo_root`, `test_does_not_modify_sys_path`. Approved additions to B3's interface: `--papers-dir` (default `eval/papers`), exit 3 when Ollama is down and 4 when an index is missing or stale (same codes as the CLI), `:` and `/` in the model name replaced by `-` in the results file name, and an expected issue's `section` may be a section name (`methods`, `front matter`) or a heading (`2 Method`). B1 measured: 5 passed on `tests/fixtures/mini_paper.md` (ARR, llama3, n = 1), 363.0 s wall clock, 13 LLM calls.

- **2026-11-29 · Eval results are never overwritten (owner).** The results file name carries the run's start date and time, `eval/results/2026-11-29T1830_llama3.json`. A second run in the same minute gets `_2`, then `_3`. The JSON gains `started_at` (ISO, seconds) next to `date`. Tests: `test_results_file_name_has_date_and_time`, `test_runs_at_different_times_keep_both_files`, `test_runs_in_the_same_minute_never_overwrite`.

- **2026-11-29 · Eval papers (owner's choice; open question 1 decided).** The owner chose four ACL 2023 short papers (CC BY 4.0), listed in `eval/papers/CHOSEN_PAPERS.md`: `2023.acl-short.1`, `.20`, `.60`, `.110`, venue `arr`. The owner decided to commit the PDFs. Claude downloaded `.20`, `.60` and `.110` from aclanthology.org under the names in that file and checked each first-page title against it. `SOURCES.md` rows and `expected_issues.yaml` remain the owner's to write.

- **2026-12-05 · B4 done: the BASELINE eval run (owner).** The owner wrote and verified `eval/expected_issues.yaml` (AI-assisted drafting, every issue verified by the owner against the paper; tools never edit it) and the four `SOURCES.md` rows, and ran the eval: `eval/results/2026-12-05T1129_llama3.json`, code `afe48d9`, llama3, ARR, 4 papers. **Baseline: 2 of 11 expected issues found, 9 missed, 51 extra** (short-1 0/2, short-20 0/4, short-60 0/1, short-110 2/4). Committed as `a200b51`; the draft file was deleted. This file is the baseline for the improvement round below and is never overwritten.

- **2026-12-05 · Improvement 1: eval diagnostics and `--rematch` (owner).** Each run now saves every paper's full report JSON to `eval/results/<results name>_reports/<paper file>.json` (a `/` in the paper path becomes `__`), and each results entry names it in `report_file` (relative to the results folder). Each entry also lists `check_verdicts`: for every expected `check_id` issue, the check's actual verdict (`pass` / `fail` / `unverified` / `not_applicable`, or `missing` if the report has no such check) with its rationale and evidence section. `python -m eval.run_eval --rematch <results.json>` re-runs only the matching (no LLM, no Ollama) on the saved reports against the current `--expected` file, writes `<results name>_rematch.json` next to it (`_rematch_2` … on reruns; the original is never changed), and prints original vs rematched found/missed/extra per paper side by side. Files written before reports were saved (the baseline) are rematched from the results alone: raised issues = `extra` + one failed check per found `check_id` issue, and found keyword issues stay found. That is exact as long as the new matching accepts everything the old one did, and the output's `source` field says which mode was used. In that mode a missed check's verdict is `not saved`. Exit 2 for a missing/invalid results file, a paper not in it, or a missing saved report. *Why:* the baseline could say only that an issue was missed, not whether the check passed, failed elsewhere or was unverified, and changing the matcher meant re-running the LLM.

- **2026-12-05 · Improvement 2: weaknesses need a verified quote and a concrete problem (owner).** Review comments are now checked one at a time (`split_review`), like verdicts since A14 fix 2. A comment is rejected when its `paper_quote` isn't verbatim in the section (`quote_not_in_section`, the same `quote_in_text` used for checks) or it cites an id not shown (`unknown_guideline_id`); this applies to every kind. A **weakness** is also rejected when it has no quote (`no_quote`) or is generic (`generic`): its text matches "could / would / might / may (also) benefit from (a / an / some) more / clearer / better / additional / further / greater / deeper / extra / detailed". Strengths and suggestions may still have no quote. Rejected comments are dropped from the review (so the eval never sees them), kept in `SectionOutcome.rejected_comments` with reason and detail, and counted in the report: `report.json` has `sections[].rejected_comments` and `comment_rejections = {total, by_reason}`; `report.md` prints "Rejected comments: N (reason n, …)" plus a per-section line. The one retry happens only when comments were returned and **none** is usable (before: any bad quote or id threw away the whole review answer and retried); rejections are counted from the final answer only. The review prompt now says every weakness needs a quote and that "could benefit from" weaknesses are discarded. *Why:* most of the baseline's 51 extras were unquoted, generic weaknesses ("The section could benefit from more visual aids"). *Limit:* the generic rule is a phrase match, so a specific weakness worded "would benefit from more seeds" is rejected too, and a generic one worded differently passes.

- **2026-12-05 · Improvement 3: appendices are reviewed for REPRO-01..06 and ETHICS-03 (owner).** Before: lettered appendix headings (`## **A Data**`) are not top-level for the splitter, so every appendix stayed inside "References", which is never reviewed (References was 23,880 chars on short-1). Now `split_sections` ends with `_split_back_matter`: inside the References text, the first lettered heading (`A Data`, `B.1 Setup`; in plain text only `A Data` without a period, so `A. Author` stays a reference) or `Appendix…` heading starts **one** section `appendix` titled "Appendices" (its headings stay in the text; it is cut to the token budget like any section, which keeps LLM calls down). A "Responsible NLP (Research) Checklist" heading starts a new section `author_checklist` (new canonical name), which `NOT_REVIEWED` excludes: it holds the authors' answers, not the paper (the owner's p110 notes treat checklist-only statements as not in the paper). Any top-level section after References, except acknowledgments, is renamed `appendix`. `data/guidelines/checklists/arr.yaml` now lists `appendix` in `applies_to` for ARR-REPRO-01..06 and ARR-ETHICS-03 only; nothing else changed in it. The index fingerprint covers chunk id, section and rule text, not `applies_to`, so the ARR index stays valid (`doctor` all ok). Merging is unchanged: any validated pass in any section passes the check. On the eval papers: short-1 Appendices 14,418 chars (2 parts), short-20 5,930 (1), short-60 3,805 (1), short-110 none (checklist only); the references lists shrink to the real entries (no appendix or checklist bullets). Cost: about 3 more LLM calls per appendix part (one review plus 4+3 checks), about 12 calls across the four papers. *Why:* papers 1 and 20 state their licences in appendices (A; E/G), so the baseline's ARR-REPRO-02 failures on them were false alarms.

- **2026-12-05 · Improvement 4: keyword matching by word stem (owner).** A keyword now matches a weakness comment when the old rule holds (case-insensitive substring) **or** its word stems appear as consecutive word stems in the comment (`eval.matching.keyword_in`). `stem()` is simple suffix stripping: lower-case, remove one of `ations ation ments ment ings ing ions ion ness edly ed ers er es ly s` (longest first; never `s` after `ss`) if at least 3 letters remain, then trailing `e`s (keeping 3 letters). So select / selection / selecting / selected → `select`, agree / agreed / agreement → `agr`, large / larger → `larg`. It applies to every keyword issue; check_id issues are unaffected. Because of the OR, every strict match is still a match, which is what makes the results-only rematch of the baseline exact (Improvement 1). Results and rematch files record `"matching": "stemmed"`, and a rematch also records `original_matching` (`"strict"` when the field is absent). Crude by design: `paper`/`papers` → `pap`, `class`/`classes` differ.
  **Baseline rematched** (`python -m eval.run_eval --rematch eval/results/2026-12-05T1129_llama3.json` → `eval/results/2026-12-05T1129_llama3_rematch.json`, source "results only"; the baseline file's SHA-256 was unchanged):

  | Paper | Baseline strict: found / missed / extra | Baseline stemmed: found / missed / extra |
  |---|---|---|
  | acl2023-short-1 | 0 / 2 / 13 | 0 / 2 / 13 |
  | acl2023-short-20 | 0 / 4 / 14 | 0 / 4 / 14 |
  | acl2023-short-60 | 0 / 1 / 13 | 1 / 0 / 12 |
  | acl2023-short-110 | 2 / 2 / 11 | 2 / 2 / 11 |
  | **Total (11 expected)** | **2 / 9 / 51** | **3 / 8 / 50** |

  The one change: p60-informal-selection (`related work`, keyword `selection`) now matches "2 Related work (part 1/2): weakness 1: The authors' informal procedure for selecting papers may raise concerns about the representativeness of the reviewed works.", a genuine hit that strict matching missed on the word form. This rematch shows only the matching change. Improvements 2 and 3 change the review itself and need a new eval run (owner).

- **2026-12-05 · Second eval run, after Improvements 2–4 (owner).** `eval/results/2026-12-05T1311_llama3.json` with reports in `2026-12-05T1311_llama3_reports/`, code `9e33034`, llama3, ARR, 4 papers, stemmed matching. **2 of 11 found, 9 missed, 42 extra** (baseline strict 2 / 9 / 51; baseline stem-rematched 3 / 8 / 50, the fair comparison because both use stemmed matching).

  | Paper | Baseline llama3 (stemmed): found / missed / extra (checks + comments) | New llama3: found / missed / extra (checks + comments) | qwen2.5:7b: found / missed / extra (checks + comments) | Comments rejected: new llama3 / qwen |
  |---|---|---|---|---|
  | acl2023-short-1 | 0 / 2 / 13 (3 + 10) | 0 / 2 / 9 (2 + 7) | 0 / 2 / 19 (1 + 18) | 22 (11 generic, 8 no quote, 3 quote not in section) / 21 |
  | acl2023-short-20 | 0 / 4 / 14 (3 + 11) | 0 / 4 / 8 (2 + 6) | 0 / 4 / 19 (3 + 16) | 18 (7 / 7 / 4) / 11 |
  | acl2023-short-60 | 1 / 0 / 12 (2 + 10) | 0 / 1 / 15 (5 + 10) | 0 / 1 / 27 (1 + 26) | 18 (11 / 4 / 3) / 11 |
  | acl2023-short-110 | 2 / 2 / 11 (2 + 9) | 2 / 2 / 10 (2 + 8) | 0 / 4 / 11 (1 + 10) | 13 (4 / 7 / 2) / 18 |
  | **Total** | **3 / 8 / 50 (10 + 40)** | **2 / 9 / 42 (11 + 31)** | **0 / 11 / 76 (6 + 70)** | **71 / 61** |
  | Wall time (sum of node times, sequential) | not recorded (no reports saved) | 77.0 min (14.6 / 30.9 / 17.2 / 14.3) | 70.6 min (19.2 / 14.5 / 14.7 / 22.2) | |
  | LLM calls | not recorded | 88 | 92 | |
  | All check verdicts (72 = 18 checks x 4): pass / fail / n/a / unverified | not recorded | 46 / 13 / 5 / 8 | 43 / 6 / 14 / 9 | |
  | LLM check verdicts only (52): pass / fail / n/a / unverified | not recorded | 30 / 9 / 5 / 8 | 27 / 2 / 14 / 9 | |

  The qwen run is `eval/results/2026-12-05T1630_qwen2.5-7b.json` with its reports, code `f5c8dc5`, set by `REVIEWER_MODEL=qwen2.5:7b`. Nothing else changed. Its reports still say "Automated review by local llama3" because `src/report.py` hard-codes the model name in `DISCLAIMER`.

  Paper by paper:
  - **short-1.** Same issues missed. The false ARR-REPRO-02 fail is gone, because the licence is in Appendix A, now reviewed (Improvement 3). Comment extras 10 → 7. Two of the remaining 7 are the same text ("does not discuss potential risks or ethical considerations") from two front-matter parts.
  - **short-20.** Same 4 missed. The false ARR-REPRO-02 fail is gone (licences in appendices E/G, Improvement 3). Comment extras 11 → 6, the largest drop.
  - **short-60 (position paper).** Lost p60-informal-selection. This run's related-work section produced no comment on how the papers were selected. The Appendices part has only a *strength* about "the informal procedure for selecting papers", and strengths are not matched. Three new false check fails, all from the newly reviewed Appendices section: ARR-REPRO-01 ("no existing artifacts are used or credited"), REPRO-05 and REPRO-06. Each should be not_applicable for a position paper. REPRO-05 even quotes "Since our paper is first and foremost a position paper…" as evidence for its fail. REPRO-02 and REPRO-04 were correctly not_applicable on the same section.
  - **short-110.** Same 2 found (ARR-REPRO-02, REPRO-06 fail with specific rationales) and the same 2 missed. Comment extras 9 → 8.

  **Owner's findings, checked against the reports.**
  - All 6 check-based misses had verdict **pass**: p1/p20 ARR-ETHICS-01, p20 REPRO-04, p20 ETHICS-03, p110 ETHICS-02, p110 REPRO-05. The other 3 misses (p1-only-small-models, p20-no-agreement, p60-informal-selection) are keyword issues, which have no verdict.
  - Several of these passes restate the rule as the rationale (rubber-stamping). Both ETHICS-01 passes read "The limitations name the strong assumptions behind the results and how far the claims reach." p20 REPRO-04: "Model sizes, compute used, and hardware are reported." p20 ETHICS-03: "…how annotators were recruited and paid, and how consent was obtained."
  - The 3 false REPRO fails on the position paper are confirmed (above).

  **Effect of the improvements.** Improvement 2 removed 9 comment extras, through 71 rejected comments across the four papers. Improvement 3 fixed the two REPRO-02 false alarms it targeted, but on short-60 it brought in three new false fails. Recall did not improve: the misses are lenient passes, not missing comments. Next: compare models with no code change (qwen2.5:7b, owner's run), then Phase C2.

  **qwen2.5:7b (owner's findings, checked against the reports).** 0 of 11 found, 76 extra.
  - **Wrong not_applicable verdicts.** qwen gave 14 n/a verdicts (llama3: 5). On the A3DS dataset paper (short-110) it rated ARR-REPRO-02 n/a with "No datasets, code, or models are used or released", which loses the p110-dataset-licence hit. It also rated REPRO-05 n/a there ("does not describe the experimental setup…"). On short-20 it rated REPRO-04 n/a ("does not describe any computational experiments").
  - **Missed ARR-ANON-01 on 3 of 4 camera-ready papers** (short-1, -60, -110). There it is unverified, not fail: the whole front-matter compliance answer was unusable because the author-line quote was not verbatim. llama3 failed ANON-01 on all 4.
  - **Far more noise.** 70 comment extras against llama3's 31, although it had fewer comments rejected (61 against 71).
  - **Rubber-stamping persists.** p1/p20 ETHICS-01, p20 ETHICS-03 and p110 ETHICS-02 still pass. qwen has only 2 LLM fails in 52 verdicts.
  - About 8% faster in total (70.6 against 77.0 min), with 4 more LLM calls.

  **Decision (owner): keep llama3 as the default.** qwen2.5:7b remains usable through `REVIEWER_MODEL`.

- **2026-12-05 · Phase B finished; no more tuning (owner).** Review quality is not changed further in this plan. The **README Evaluation section (Task C4)** uses this table, with the note below it verbatim:

  | Run | Model | Code | Matching | Found | Missed | Extra | Results file |
  |---|---|---|---|---|---|---|---|
  | Baseline | llama3 | `afe48d9` | strict | 2 | 9 | 51 | `eval/results/2026-12-05T1129_llama3.json` |
  | Baseline, rematched | llama3 | `afe48d9` (matched at `9e33034`) | stemmed | 3 | 8 | 50 | `eval/results/2026-12-05T1129_llama3_rematch.json` |
  | After Improvements 2–4 | llama3 | `9e33034` | stemmed | 2 | 9 | 42 | `eval/results/2026-12-05T1311_llama3.json` |
  | Model comparison | qwen2.5:7b | `f5c8dc5` | stemmed | 0 | 11 | 76 | `eval/results/2026-12-05T1630_qwen2.5-7b.json` |

  All runs: n = 4 papers (ACL 2023 short papers, CC BY 4.0, venue ARR), 11 owner-verified expected issues. Note: "AI-assisted drafting of expected issues, each verified by me against the paper." Paper 1 (`2023.acl-short.1`) was also used during development. The README states this too.

- **2026-12-05 · C2: the single Streamlit app (owner's layout).** `src/ui/app.py`, started by `python run_app.py`. Sidebar: Ollama/model status (the `check_ollama` message, e.g. "Start it with: ollama serve"), one line per venue index (ready / missing / stale with the rebuild command), settings. Main: venue (IEEE / ACM / ARR), upload (PDF/DOCX/TXT/MD), **Review** (disabled until Ollama is up and a file is chosen). A live `st.status` writes one line per `ProgressEvent`. Results are kept in `session_state` in four tabs: **Summary** (notes, `st.metric` cards for the overall and per-category scores, each showing its check count, e.g. "16 checks: 12 passed, 4 failed"; unverified and n/a lists; rejected comments; wall clock and LLM calls), **Checks** (a table with the verdict cell colour-coded: green pass, red fail, grey n/a, amber unverified; plus rationale, evidence quote, evidence section and guideline citation), **Section comments** (one expander per section, titled with its comment, rejection and error counts), **Downloads** (report .md and .json; the same wall-clock line and `run` block as the CLI). Theme in `.streamlit/config.toml` (light, navy primary `#1f4e79`, port 8501, no usage stats). No emoji in headings (tested).
  Departures from the C2 text: (1) the upload is written under its own name inside a `TemporaryDirectory`, removed in `finally`, not as a `NamedTemporaryFile`, so the report shows the real file name and not `tmpXXXX.pdf`. (2) The display logic is in `src/ui/view.py`, which is pure and unit-tested in `tests/ui/test_view.py`. (3) `tests/ui/test_app.py` adds four tests to the planned three: missing-index hint, Review disabled without an upload, results render in four tabs (from `tests/ui/report_fixture.py`), and no emoji in headings. (4) `run_app.py` prints `[ok]`/`[warn]` for Ollama and each index, never exits on them, and runs `streamlit run src/ui/app.py`.
  Owner's manual check (C2 step 4) is still open: review a paper in the app and watch one progress line per section arrive during the run.

- **2026-12-05 · C3 done; Tasks C3d–C3f and C3a–C3c added before C4 (owner).** C3 committed as `74a6a22` after the owner's condition held (C2 tests pass, the app starts). The CV tracker's "Done when" was expanded, and an assessment of the code at `74a6a22` found:
  - **Planner:** only partly there. `split_node` splits by rules, but check assignment is hidden in the worker. → C3e.
  - **Parallel workers:** the `Send` fan-out with `operator.add` reducers is real map-reduce. But the whole worker body, retrieval included, ran inside `llm_lock`, so no work overlapped. The A12 note "two sections may retrieve concurrently" stopped being true at `2e1f174`. → C3e moves retrieval out of the lock.
  - **Judge:** missing. `compliance` and `aggregate` are deterministic reducers. → C3f, deterministic only, flags only (owner: no LLM call, never changes the score).
  - **Failure handling:** one retry on invalid output exists. There were no request timeouts, no retry on transient errors, and no fallback model, and `OllamaUnavailableError` escaping a worker aborted the whole run. → C3d.
  Owner rules: Claude drafts `eval/retrieval/questions.yaml` and the 30 faithfulness pairs, then stops for the owner to verify or label. Claude never edits either file afterwards. Claude may run the retrieval eval itself (no LLM) only after the owner has verified the questions.
  Rulings (C3d):
  - `llm_timeout_s` defaults to 600 s. The slowest llama3 section in `2026-12-05T1311_llama3` averaged 194 s per call, so 300 s would cut off real work.
  - `fallback_model` defaults to `None`. A silent model switch would mix models in eval numbers, so the owner turns it on with `REVIEWER_FALLBACK_MODEL=qwen2.5:7b`, and the report names the model used per section.
  - A retry re-runs the whole section, both calls. Cost: when only the compliance call timed out, the review call is repeated.

- **2026-12-05 · C3d, C3e and C3f done; the C3a questions are drafted and wait for the owner.**
  - **C3d** (`d649dec`):
    - Any `httpx.TransportError` counts as a dropped connection: refused, reset, or dropped mid-response. ollama-python only wraps `ConnectError`, so a mid-response drop would otherwise have crashed the run.
    - `doctor` also checks the fallback model when one is set.
  - **C3e** (`2a4ddf4`):
    - `NodeTiming.seconds` stays time holding the LLM lock. Retrieval now runs before the lock is taken and is reported as `retrieval_s`, not added to the step total. Lock-held intervals never overlap, so steps plus overhead still equal the wall clock. Cost: the overhead now includes any retrieval that didn't overlap another section's LLM work.
    - Plan events reuse the existing custom-event shape, so `progress.py` needed no change.
  - **C3f** (`e562feb`):
    - A duplicate weakness is the same normalized quote, or a content-word Jaccard of at least 0.6, across different section labels. Cost: paraphrased duplicates below 0.6 are missed.
    - The app's Summary tab shows the judge flags and the review plan.
  - **C3a:**
    - The harness (`5fd22d5`) refuses a questions file with `verified_by_owner: false`.
    - `eval/retrieval/questions.yaml` has 30 queries (10 per venue: 7 questions and 3 excerpts each), drafted by Claude. Claude has not run the eval on them.
    - ACM's official chunk ids (`acmart-guide#…`, `ccs-2012#…`, `human-participants-policy#…`, `proceedings-template#…`) come from owner-saved raw files that are gitignored. If those files change, the ids and the results change too. Each results file records the index fingerprints.

- **2026-12-05 · C3a baseline run; C3b sample changed (owner).**
  - **Baseline** (`eval/results/retrieval_2026-12-05T1930_baseline.json`, n=30, no reranker): hit@1 0.533, hit@3 0.800, hit@4 0.833, MRR 0.675. Plain questions (n=21): hit@4 1.000, MRR 0.881. Section excerpts (n=9), which match how the reviewer actually queries: hit@1 0.000, hit@4 0.444, MRR 0.194.
  - **C3b:** the plan assumed about 240 citations, a miscount by Claude. The llama3 reports hold only 19 review comments that cite a passage. Their 52 verdict citations all cite their own check's rule, which the prompt always includes, so they are not informative. Owner's choice: label all 19 llama3 pairs plus a seeded random 11 from the qwen2.5:7b reports (50 available, same ARR index), with counts reported per model and never pooled.
  - Ruling (Claude): the label file hides the model and the sources file maps each pair to its model, so labels are blind. Cost: none.

- **2026-12-05 · C3c reranker before/after; owner's faithfulness labels committed.**
  - **Labels** (`41cc138`): the owner says the first-pass labels were suggested by Claude in the chat app, blind to the model, and the owner reviewed each one. The README must say so. The committed file still has `labelled_by_owner: false`, so `--summarize` refuses to run until the owner sets it.
  - **Model id:** the canonical id is `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0); `-L-6-` redirects to it.
  - **Rulings:** `reranker_model` defaults to `None`, so the paper eval's setup is unchanged and turning it on is the owner's call. It reranks the FAISS top 20.
  - **Runs** (same 30 queries, same questions SHA-256): `retrieval_2026-12-05T1940_no-reranker.json`, whose rankings are identical to the 19:30 baseline, and `retrieval_2026-12-05T1941_reranker.json`.
    - Overall: hit@1 0.533 → 0.667, hit@4 0.833 → 0.900, MRR 0.675 → 0.778.
    - Excerpts (n=9): hit@1 0.000 → 0.556, hit@4 0.444 → 0.778, MRR 0.194 → 0.667.
    - Questions (n=21): hit@4 1.000 → 0.952, MRR 0.881 → 0.825.
    - 12 queries changed rank. Two hits were lost: `acm-q02` (rank 2 to a miss) and `arr-x03` (rank 2 to a miss). `acm-x01` still misses.
    - Search time per query (CPU, after a warm-up): mean 0.012 s → 0.585 s, max 0.031 s → 1.048 s.
    - The effect on the paper eval is not measured; that needs the owner to re-run `python -m eval.run_eval` with `REVIEWER_RERANKER_MODEL` set.

- **2026-12-05 · Faithfulness counts; the reranker is on by default (owner).**
  - **Faithfulness** (`eval/results/faithfulness_2026-12-05T1956.json`). Owner labels, first pass suggested by Claude in the chat app, blind to the model, with the owner reviewing each one. Counts per model, never pooled:
    - llama3, n=19: supports 11, partly 6, does_not_support 2.
    - qwen2.5:7b, n=11: supports 2, partly 5, does_not_support 4.
  - **Reranker decision (owner):** `reranker_model` now defaults to `cross-encoder/ms-marco-MiniLM-L6-v2`, superseding the C3c ruling "default `None`". `REVIEWER_RERANKER_MODEL=none` (also `off` or empty) turns it off, and any other value picks a different model. `doctor` prints the reranker line.
  - **Basis, on the same 30 owner-verified queries:**
    - Overall: MRR 0.675 → 0.778, hit@4 0.833 → 0.900.
    - Section excerpts (n=9, the reviewer's real query form): hit@4 0.444 → 0.778, MRR 0.194 → 0.667.
    - Plain questions (n=21): hit@4 1.000 → 0.952.
    - Search time per query on the CPU: mean 0.012 s → 0.585 s.
  - **Consequence:** the four paper-eval runs so far were measured without the reranker. The owner runs one more paper eval with it on, which also gives the real lock-wait and retrieval timings for the README. The retrieval eval harness stays explicit: no reranker unless `--reranker` is given.

- **2026-12-06 · Paper eval with the reranker on (owner ran it).**
  - **Run:** `eval/results/2026-12-05T2000_llama3.json` and `_reports/` (llama3, reranker `cross-encoder/ms-marco-MiniLM-L6-v2`, no fallback model, n=4 papers, 11 expected issues). Found 2/11, extra 28. The previous llama3 run without the reranker (`2026-12-05T1311_llama3.json`) found 2/11 with 42 extra.
  - **Found set changed:**
    - Gained `p20-limitations-scope`.
    - Lost `p110-dataset-licence`: ARR-REPRO-02 is now wrongly `not_applicable` ("No artifacts are used or released"), though the paper releases the A3DS dataset.
  - **Extras:** down by a third (42 → 28): short-1 9 → 8, short-20 8 → 7, short-60 15 → 9, short-110 10 → 4.
  - **Judge:** 2–3 contradiction flags per paper (short-1: 3, the others: 2). No failed sections and no fallback model; Claude checked the reports.
  - **Timings (owner):** another GPU-heavy program was running on the laptop during papers 1–3. There were no timeouts, retries, fallbacks or failed sections; the owner checked. Even so, the timings for acl2023-short-1, -20 and -60 in this run are NOT representative and must not be used in the README. acl2023-short-110 ran clean. README timings use the clean runs (A14 and `2026-12-05T1311_llama3`) plus acl2023-short-110 from this run, and the README says which.

- **2026-12-06 · C4: generated graph diagram and README rewrite.**
  - `scripts/export_mermaid.py` writes `docs/graph.mmd` from the compiled graph, built with dummy deps (no Ollama, no index). The README embeds it.
  - `tests/test_readme.py` has 20 tests, beyond the five planned. Among the additions:
    - Each paper-eval row's found/missed/extra must equal its results file's totals.
    - The retrieval before/after numbers and the questions note must match the files.
    - The faithfulness counts and the owner's labelling wording must match.
    - Performance must use only the clean runs, and none of the three non-representative step totals may appear.
    - The README must state the ARR D1–D5 limitation, the anonymity note, "never changes the score", "rule-based planner" and the AI-assisted-development line.
    - The removed components must not be mentioned.
  - Rulings (Claude):
    - The README's paper-eval table is the agreed four-run table plus the reranker run as a fifth row.
    - The eval runner records no per-paper wall clock, so those rows say "sum of steps".
    - The licence section says plainly that there is no licence file yet. Choosing one is the owner's call.
    - The owner's development line, in the README's third person: "Built with AI-assisted development (Claude Code); design decisions, checklist review and evaluation are by the author."
- **2026-12-06 · README review (owner).**
  - **Voice:** the README says "the author (Vinit Kumar)" throughout, including the expected-issues note and the faithfulness labelling line. The quoted `Note: "..."` form is gone.
  - **"At a glance"** added, with every number tested against the results files:
    - Excerpt hit@4 0.444 → 0.778 (n = 9).
    - 2–3 of 11 issues found.
    - In `2026-12-05T2000_llama3`, 5 of the 9 missed issues had their check judged pass (1 more was `not_applicable`). This backs the owner's "small local models pass checks too easily".
    - The test count comes from `pytest --collect-only`: 349 after this change's 6 new README tests (the owner wrote 343, the count before them).
  - **MIT `LICENSE`** (copyright 2026 Vinit Kumar), for the code only. `eval/papers/` stay CC BY 4.0 by their authors, and the guideline texts are not redistributed.
  - **"Demo" placeholder** for the C5 screenshots in `docs/img/`.
- **2026-12-06 · C5 visual review fix 1: headings that start with a section name (owner).**
  - **Bug:** "1 Introduction and Related Work" was canonicalised as `related_work`, because the keyword "related work" is checked before "introduction" and matches anywhere in the heading. As a result, IEEE-STRUCT-02 falsely failed, and the plan marked the section "review only", skipping IEEE-PRES-05/06.
  - **Fix:** `canonical_name` first checks whether the heading starts with a section name: introduction, related work/background/prior work, method, experiment/result/evaluation, discussion, conclusion, limitation, ethic, acknowledg, reference/bibliography, appendix/supplementary or abstract. Only then does it fall back to the old keyword pass. Model words ("model", "approach") stay in the keyword pass.
  - **Effect on the eval papers:** acl2023-short-110's section 1 is now `introduction` (it was `related_work`); the other three papers are unchanged. This changes behaviour after the measured eval runs.
- **2026-12-06 · C5 fix 2: one comment rule for all kinds (owner).**
  - Strengths and suggestions now follow the weakness rule:
    - A verbatim `paper_quote` from the section, or the comment is rejected as `no_quote`.
    - No "could benefit from more …" (`generic`).
  - New for every kind, also `generic`:
    - Generic praise ("clean and easy to read", "well written", "easy to follow", "well organized", "clear and concise").
    - A suggestion to add a section the paper already has ("consider adding a brief abstract" when there is an abstract). The planner now passes the paper's canonical section names in `SectionTask.paper_sections`.
  - Rejections are counted and shown as before; the reasons are unchanged and the detail names the kind.
  - The review prompt states the rule.
  - **This changes behaviour after the measured eval runs.** Every paper-eval result in the README used the earlier rule (only weaknesses needed a quote), and the README says so; new runs are not directly comparable.
  - One older test changed to the new rule: `test_strengths_and_suggestions_may_have_no_quote` became `test_strengths_and_suggestions_need_a_quote_too`.
- **2026-12-06 Â· C5 fix 6: no Deploy button; the progress list stays open (owner).**
  - `client.toolbarMode = "minimal"` hides the Deploy button and the developer menu entries.
  - **Stray "â–ª" at the top after a review: cause found, not a glyph in the app.** AppTest found no "â–ª" in any element, and in a real browser the top of the page after a review showed only the toolbar. The owner's "â–ª" was most likely the toolbar's Stop square (or the running icon) left over from the run; with the minimal toolbar there is no Deploy button, and the app itself renders nothing there. If it still shows after this change, a screenshot is needed.
  - **Found while checking in the browser:** in Streamlit 1.67, `st.status.update()` clears `expanded` when the argument is omitted, so the status collapsed on the first progress update and the list of completed steps was hidden. Every running update now passes `expanded=True, state="running"`; a test patches `StatusContainer.update` to check it.
- **2026-12-06 Â· C5 fix 7: theme in `.streamlit/config.toml`, no custom CSS (owner).**
  - One accent, deep indigo `#3730a3` (7.4:1 on white, so white text on primary buttons is readable). Soft off-white page `#f6f7fb` with white `secondaryBackgroundColor`, so inputs and cards read as white panels. Subtle `#e1e4ee` borders, `baseRadius` 10px, and verdict colours (green pass, red fail, amber unverified, grey n/a) all at least 4.5:1 on white. A test checks these contrast ratios.
  - **Inter is self-hosted, not loaded from Google Fonts.** Loading it from Google would make the browser contact a cloud service, which contradicts "runs locally". The Latin subset (48 KB, variable 400â€“700) and its OFL licence are in `src/ui/static/fonts/`, declared with `[[theme.fontFaces]]` and `server.enableStaticServing`. Streamlit serves the `static/` folder next to the app script, which is why the folder is under `src/ui/`. The README licence section names the font.
- **2026-12-06 Â· C5 fix 8: compact header and one input card (owner).**
  - The header has the app name with a Material icon, a one-line description, and three badges: "Local Â· llama3", "RAG + LangGraph" and the selected venue's full name. The venue badge follows the picker, because the header is placed in a container that is filled after the picker runs.
  - The venue picker is now `st.segmented_control` (three options, so they stay visible instead of sitting in a dropdown). It sits beside the upload in one bordered card, with Review as a full-width primary button under the picker.
  - The old test `test_venue_selector_has_three_venues` became `test_venue_picker_has_three_venues`.
- **2026-12-06 Â· C5 fix 9: results overview (owner).**
  - The score cards are bordered, and the overall card is wider and has a progress bar, so it stands out most. The category cards share one height.
  - A small stacked bar chart shows passed, failed, unverified and n/a checks per category, with the same colours as the verdict badges and a text legend.
    - **Built with Altair, not `st.bar_chart`.** The built-in chart binds zoom to the mouse wheel, so scrolling the page over it zoomed the axis into negative counts, and it cut long labels to "Ethics & reprodâ€¦".
    - The Altair chart is static, uses whole-number ticks and shows full category labels. A test checks the spec.
    - The y axis is ordinal. A nominal y axis rendered with zero height under Streamlit's `autosize: fit`.
  - The Unverified and Not applicable lines list each check with its verdict badge.
  - Section headings (Judge flags, Review plan, Review of â€¦) get one Material icon each, and the download buttons a download icon. No emojis.
- **2026-12-06 Â· C5 fix 10: sidebar status as compact badges (owner).**
  - One badge each for: Ollama (green "Ollama Â· llama3", or red "Ollama offline"), each index (green "IEEE Â· 39 chunks", orange "stale", red "missing") and the reranker (green "Reranker on", grey "Reranker off").
  - Each badge has an icon and a text state, so colour is never the only cue. A badge that needs action shows its message as a caption under it: the Ollama error, or the index rebuild command.
  - One caption line keeps the context size and embedding model. The model name is already in the Ollama badge.
- **2026-12-06 Â· C5 fix 11: section comments as tidy rows (owner).**
  - Each comment is a bordered row:
    - a kind badge with an icon and the word (green Strength, red Weakness, blue Suggestion);
    - the comment text;
    - the paper quote as a Markdown block quote;
    - the guideline citation as a small caption with a book icon.
  - Model text is Markdown-escaped. The expander title still gives the comment, rejected and error counts.
- **2026-12-06 Â· C5 fix 12: "How it works" empty state (owner).**
  - Before a review, the page shows five equal-height bordered steps under a "How it works" heading: Plan â†’ Retrieve â†’ Review â†’ Judge â†’ Score. Each step has a Material icon, a number, its name and one plain sentence.
  - The steps disappear once a result is shown. The texts live in `view.HOW_IT_WORKS`, so they are unit-tested.
  - **Checked in a real browser after fixes 6â€“12** (headless Streamlit on 127.0.0.1, `tests/fixtures/mini_paper.md`, IEEE, 299 s, 11 LLM calls):
    - the status box stays open with the growing step list;
    - no Deploy button;
    - Inter loads from `/app/static/`;
    - the results tabs, chart, badges and comment rows render as intended.
  - The C5 screenshots in `docs/img/` are still for the owner to take.
- **2026-12-06 Â· C5 final polish from the owner's screenshots.**
  - **Check ids stay on one line.** `st.table` has no per-column width or nowrap setting, and custom CSS is out, so the ids in the Checks table use non-breaking hyphens (U+2011). The table wraps the rationale and evidence but never breaks inside "IEEE-PRES-01". Trade-off: text copied from that column contains U+2011, not "-". The downloaded reports keep plain ids.
  - **Score card headings wrap.** `st.metric` labels are truncated with an ellipsis, with no option to wrap. Each card now shows its heading as bold Markdown, and the metric keeps its label, collapsed, for assistive technology.
  - **Every card has a progress bar** (owner preferred every card over none). A category with nothing scored shows an empty bar next to "â€”" and "none scored". The overall card stays the widest.
  - **No anchor link icons on headings** (`anchor=False` on the title and every subheader).
- **2026-12-06 Â· C5 demo screenshots (owner).**
  - The owner took six screenshots: 01-overview, 02-progress, 03-summary, 04-review-plan, 05-checks and 06-comments. They are cropped to the app and come from a review of acl2023-short-110.pdf on IEEE (542 s, 17 LLM calls), run after the UI and comment-validation changes.
  - They are embedded in the README Demo section with captions. The section notes that this run used the stricter comment rule added after the measured eval runs.
  - A README test checks that every image the README links exists. Another checks that the Demo section embeds the six screenshots in order, with alt text and the rule note. These replace the placeholder test.
  - Seen in 03-summary, not changed: the wrapped "Ethics & reproducibility" heading pushes that card's score one line lower than the others.

## Risks & open questions

**Risks**
1. **Speed on a 4 GB GPU.** llama3 8B spills to CPU. ~16 calls per paper could take many minutes. *Mitigation:* A14 measures it. If it's too slow, lower `section_token_budget`, skip `front_matter`, or (owner's call) try a smaller model via `REVIEWER_MODEL`.
2. **llama3 verdict quality.** Structured output guarantees shape, not correctness. Quote verification stops fabricated evidence but not wrong judgments. *Mitigation:* the eval measures it, and the README states it.
3. **Ollama context default.** Ollama truncates prompts silently if `num_ctx` isn't set. *Mitigation:* `make_llm` sets 8192 (tested) and `structured_call` refuses prompts that are too long.
4. **Heading detection on real PDFs** (two-column IEEE, unnumbered headings). *Mitigation:* pymupdf4llm headings + numbered/known-name fallback + a `body` fallback. LLM checks for undetected sections become `unverified` (visible, unscored), not silent failures.
5. **Checklist fidelity / copyright.** AI paraphrase could drift from the source or stay too close to it. *Mitigation:* owner review per venue, the 8-word-overlap test when raw docs are present, and a source URL + section on every item.
6. **Windows install pain.** torch/faiss wheel availability for cp312 at execution time, long paths, the space in the user path. *Mitigation:* CPU torch installed first and checked, FAISS index I/O via Python bytes, tests use paths containing spaces.
7. **Version drift.** LangGraph/langchain APIs change quickly. *Mitigation:* exact pins, and `structured_call` is the only place touching langchain-ollama.
8. **Eval size.** 3–5 papers is a tiny sample. *Mitigation:* the README always states *n* and makes no generalised accuracy claims.
9. **ACM checklist is smaller (9 items: 4 deterministic, 5 LLM).** ACM's official pages contain fewer rules checkable from a paper's text; the owner decided (2026-11-29) not to pad it, dropping two weak items and the "ACM Reference Format" check (review versions often lack it). The minimum item count for ACM is therefore 9, not 12. *Effect:* ACM scores rest on fewer checks than IEEE/ARR, so they are less comparable across venues; the report shows the check count next to every score.
10. **ARR AI-use disclosure is out of scope.** ARR collects AI-assistant disclosure in the submission form (Responsible NLP checklist E1), and review versions must not contain Acknowledgments, so it cannot be checked from review-version text. The owner dropped ARR-ETHICS-04 (2026-11-29). The README limitations must say so.

11. **llama3 answers "pass" without a quote (A14, 2026-11-29). Mitigated 2026-11-29 by (a), (b), (c) + quote matching: unverified LLM checks 12/13 → 5/13 on the A14 paper (Decision log, run 3); (d) deferred.** In the after run, 6 of 7 failed compliance calls failed only because every verdict was "pass" with an empty `paper_quote`, even after the retry, so 12 of 13 ARR LLM checks were unverified. The rule "pass needs a verified quote" stays (owner). *Options for the owner, none taken yet:* (a) make the reason name the check id (a fix-2 defect, small); (b) prompt wording: put `paper_quote` before `verdict` in the schema field order and/or add a one-line example of a pass with a quote (prompt wording is "left to the builder", but this changes measured behaviour, so ask first); (c) strip surrounding `[ ]` in `normalize_chunk_id` (seen once); (d) one check per call for checks that failed (more calls, slower). Decide before B1, because B1's assertions need at least one validated verdict (`any(o.review ...)` is fine, but the eval needs LLM checks that resolve).

**Open questions for the owner**
1. ~~Should eval PDFs (CC-BY) be committed, or kept local with only `SOURCES.md` committed?~~ **Decided 2026-11-29 (owner): commit them.** All four ACL 2023 short papers (CC BY 4.0) are committed in `eval/papers/`; see Decision log.
2. If A14 timing is poor, is a smaller or faster model acceptable, or must it stay `llama3`?
3. Is the stretch goal C6 wanted even if a three-venue run takes 3× as long?
4. Checklist weights (1–3): accept my drafted weights, or set them yourself during review?
