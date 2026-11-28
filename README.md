# AI Research Paper Reviewer

A Streamlit app that takes a research paper (PDF, TXT or DOCX), runs a set of
rule-based checks on it, and shows scores, charts and improvement suggestions.

> **What this project is today.** Earlier versions used CrewAI agents and a FAISS
> vector store for RAG. Those were removed (see `SIMPLIFICATION_SUMMARY.md`).
> The current code has **no CrewAI, no FAISS, no embeddings and no RAG**. All
> scoring is done with keyword matching and simple text statistics in Python.
> The app connects to a local Ollama server at startup, but **none of the
> analysis steps send prompts to the model** (see [Role of Ollama](#role-of-ollama--llama3)).

---

## What it does

1. **Upload** a paper in the sidebar (PDF, TXT or DOCX).
2. **Text extraction** (`src/ingestion/pipeline.py`)
   - PDF: PyMuPDF, falling back to pdfplumber.
   - TXT: UTF-8, falling back to Latin-1.
   - DOCX: python-docx (paragraph text only).
   - Regex-based detection of the abstract, introduction, methodology, results,
     conclusion and references sections.
   - The upload is written to a temporary file, processed, and deleted. Nothing
     is saved to disk.
3. **Pick a target venue** from a fixed list: IEEE Conference, ACM Conference,
   Springer Journal, Nature Journal, Science Journal.
4. **Start Analysis**. The coordinator runs four rule-based "agents" and some
   extra heuristics, then the page shows the results.
5. **Export** the results as JSON or as plain-text reports.

## Architecture

```
run_app.py                      Launcher: checks packages + Ollama, starts Streamlit
src/
├── ui/
│   └── streamlit_app.py        The app (StreamlitUI): upload, venue select, results, charts, export
├── ingestion/
│   └── pipeline.py             IngestionPipeline: text extraction + regex section detection
├── agents/
│   ├── evaluation_coordinator.py   Runs the agents in sequence and builds the result dict
│   ├── paper_analyzer.py           Structure check (section keywords)
│   ├── compliance_checker.py       Four basic compliance checks
│   ├── quality_scorer.py           Weighted structure/length score
│   └── venue_recommender.py        Rule-based venue matching
└── utils/
    └── llm_connector.py        LLMConnector: Ollama HTTP client (health check, model info, generate())
data/guidelines/ieee_conference_guidelines.md   Sample guideline text (not read by the code)
tests/                          Out-of-date tests (see Testing)
```

Data flow:

```
upload ─► IngestionPipeline.process_file()
            └─► {full_text, sections, abstract, word_count, ...}
                     │
Start Analysis ─► EvaluationCoordinator.analyze_paper(paper, venue)
                     ├─ PaperAnalyzer.process()      → structure score
                     ├─ QualityScorer.process()      → quality score
                     ├─ VenueRecommender.process()   → ranked venues
                     ├─ ComplianceChecker.process()  → compliance score
                     └─ helper heuristics            → reference, readability, domain,
                                                       reviewer comments, keywords, readiness
                     │
                StreamlitUI.display_results()  → metrics, matplotlib/seaborn/plotly charts, export
```

The "agents" are plain Python classes with a `process(dict) -> dict` method.
They run one after another in a single function call; there is no agent
framework, no message passing between agents, and no planning loop.

## How each score is calculated

All checks are case-insensitive substring searches over the extracted text.

| Score | How it is computed |
|---|---|
| **Structure** (`PaperAnalyzer`) | % of 6 checks that pass: "abstract" in the first 1000 characters; "introduction"; "methodology" or "method"; "results"; "conclusion"; "references" or "bibliography". |
| **Quality** (`QualityScorer`) | `0.4 × structure + 0.3 × min(100, words/3000 × 100) + 0.3 × min(100, chars/15000 × 100)` |
| **Compliance** (`ComplianceChecker`) | % of 4 checks that pass: has abstract; has references; at least 2000 words; has introduction, method, results **and** conclusion. |
| **Overall** | Mean of structure, quality and compliance. Shown as "Publication Readiness". |
| **Reference** | Counts occurrences of `references`, `bibliography`, `[1]`, `[2]`, `[3]` and maps the count to a fixed score (e.g. 15–30 → 85). |
| **Readability** | Average words per sentence (counted from `.`, `!`, `?`) mapped to a band score, blended 60/40 with a length score. |

### How guideline checking really works

There is no retrieval step. The compliance check:

- does **not** read `data/guidelines/` (that Markdown file is reference text only),
- uses the **same four checks for every venue**. The selected venue only changes
  the wording of the report (`"... requirements for IEEE Conference"`),
- does not check page limits, fonts, column layout or citation style.

### Other result sections

- **Venue recommendations**: 5 hard-coded venues scored by rules (conference vs.
  journal against a 5000-word threshold, extra points for code/algorithm or
  math-symbol keywords, a prestige multiplier). Only venues scoring above 30 are listed.
- **Research domain**: counts keywords for 10 fixed domains (Machine Learning,
  NLP, Computer Vision, ...) and picks the highest. Below 2 hits it reports "General Research".
- **Citation network**: a graph of the paper, up to 5 **fixed template titles**
  (e.g. "Deep Neural Networks: A Comprehensive Survey") picked by keyword, and
  matching keywords. It does **not** parse the paper's actual references.
- **AI Reviewer Panel**: three fixed reviewer personas whose comments are
  pre-written sentences chosen by score thresholds. They are not LLM-generated.
- **Keyword cloud**: frequencies of a fixed list of ~35 academic terms (`wordcloud`).
- **Recommendations / AI Suggestions**: fixed sentences for each missing section
  and for low quality/compliance scores.
- **Section heatmap / score bar chart / radar chart**: matplotlib + seaborn.

### Processing time

`analyze_paper()` contains `time.sleep()` calls totalling about **61 seconds**
to drive a 10-stage progress bar ("Building Citation Graph...", etc.), and the
results page adds about 5.5 seconds of spinner delays. The real computation takes
well under a second. Remove the `time.sleep(...)` lines in
`src/agents/evaluation_coordinator.py` and `src/ui/streamlit_app.py` for instant results.

## Role of Ollama / llama3

`LLMConnector` (`src/utils/llm_connector.py`) talks to Ollama directly over HTTP
with `requests`. No LangChain or CrewAI is involved.

What it is used for right now:

- **At startup** it calls `GET /api/tags`. If Ollama is not reachable it raises
  `ConnectionError` and the app shows *"Failed to initialize backend"*, so
  **Ollama must be running for the app to work**. A missing `llama3` model only
  prints a warning.
- The sidebar shows the model name and size from `/api/tags`.

What it is **not** used for: none of the agents call `LLMConnector.generate()`.
That method (`POST /api/generate`) is implemented but not called anywhere, so no
review text is produced by llama3.

## Running on Windows

Tested with Python 3.12 on Windows 11.

### 1. Install Ollama and the model

1. Download and install Ollama for Windows from https://ollama.com/download.
   It runs in the background after installation (tray icon).
2. In a terminal:

   ```powershell
   ollama pull llama3
   ollama list          # should show llama3:latest
   ```

   If `ollama list` says it cannot connect, start the server with `ollama serve`.

### 2. Create the virtual environment and install packages

From the project folder, in PowerShell:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

In `cmd.exe`, activate with `venv\Scripts\activate.bat` instead. If PowerShell
blocks the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call the venv's
Python directly: `venv\Scripts\python.exe ...`.

### 3. Start the app

```powershell
python run_app.py
```

`run_app.py` checks that the required packages import, checks Ollama (a warning
only), creates some empty folders (`data/uploads`, `data/exports`,
`data/vector_store`, `logs`; currently unused), and starts Streamlit at
http://localhost:8501.

Or start Streamlit yourself:

```powershell
streamlit run src\ui\streamlit_app.py
```

### 4. Use it

1. Upload a PDF/TXT/DOCX in the sidebar and wait for "Successfully processed".
2. Choose a target venue.
3. Click **🚀 Start Analysis** and wait about a minute (see [Processing time](#processing-time)).
4. Scroll through the results. Under **Export Options**, click a button, then
   click the download button that appears:
   - *Download PDF Report*: despite the label, this downloads a **.txt** report.
   - *Download IEEE Summary*: a .txt summary.
   - *Export Analysis Results*: the full result dictionary as JSON.

## Configuration

There is no config file or `.env` support. Settings are constructor defaults in the code:

| Setting | Where | Default |
|---|---|---|
| Ollama URL | `LLMConnector(base_url=...)` | `http://localhost:11434` |
| Model | `LLMConnector(model_name=...)` | `llama3` |
| Temperature / top_p | `LLMConnector(...)` | `0.7` / `0.9` (only used by `generate()`) |
| Venue list | `StreamlitUI.display_sidebar()` and `VenueRecommender.venues` | 5 venues |

`python-dotenv` and `pydantic` are listed in `requirements.txt` but not imported by the app.

## Testing

```powershell
pip install pytest
python -m pytest tests
```

**Current status: the test suite does not run.** All 5 files fail at import
(0 tests collected) because they test classes and packages that were removed
during the simplification, for example `src.rag`, `src.scoring`,
`AcademicReviewerAgent`, `GuidelineComplianceAgent`, `DocumentParser` and
`OllamaConnector`. They need to be rewritten against the current classes
(`IngestionPipeline`, `PaperAnalyzer`, `ComplianceChecker`, `QualityScorer`,
`VenueRecommender`, `EvaluationCoordinator`).

## Legacy files

These files are left over from earlier versions and are **not used** by
`run_app.py` or `src/ui/streamlit_app.py`:

| File | State |
|---|---|
| `src/ui/main_app.py` | Fails to import (`agents.crew_manager`, `rag.rag_engine` no longer exist). |
| `src/ui/emergency_app.py` | Needs `PyPDF2`, which is not in `requirements.txt`. |
| `src/ui/streamlit_app_clean.py` | Imports, but analysis references a `rag_engine` attribute that is never created. |
| `src/utils/paper_parser.py` | Needs `PyPDF2`. |
| `src/ui/components.py`, `src/utils/file_handler.py` | Import fine but are not called by the app. |
| `README_STREAMLIT.md` | Describes an older UI; parts of it do not match the current app. |

## Troubleshooting

- **"Failed to initialize backend: Ollama is not available"**: Ollama isn't
  running or isn't on port 11434. Start it (`ollama serve` or the desktop app)
  and refresh the page.
- **"Model 'llama3' not found" warning**: run `ollama pull llama3`. The app
  still works without it, because the model isn't used for analysis.
- **`UnicodeEncodeError: 'charmap' codec can't encode character`**: fixed in
  `run_app.py` and `streamlit_app.py`, which now switch stdout/stderr to UTF-8.
  If you see it from another script, set `PYTHONIOENCODING=utf-8`.
