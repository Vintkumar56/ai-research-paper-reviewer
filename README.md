# Research Paper Reviewer (local RAG + LangGraph + Ollama)

Checks a research paper against one venue's author guidelines (IEEE conference, ACM conference or ACL Rolling Review) and writes a report with checklist verdicts, section comments and a score. Everything runs on your own machine: llama3 through Ollama, a FAISS index of guideline passages, and a Streamlit app or a command line.

Built with AI-assisted development (Claude Code); design decisions, checklist review and evaluation are by the author (Vinit Kumar).

## At a glance

- A local RAG + LangGraph reviewer for IEEE, ACM and ARR author guidelines: llama3 via Ollama, a FAISS guideline index and a cross-encoder reranker, with no cloud service.
- The cross-encoder reranker raised hit@4 on section-excerpt retrieval queries from 0.444 to 0.778 (n = 9).
- The paper eval finds 2–3 of 11 owner-verified issues with llama3 8B. The main limitation is that small local models pass checks too easily: in the newest run, 5 of the 9 missed issues had their check judged pass.
- 412 tests (`pytest -m "not ollama"`), plus 5 that need a running Ollama.

## Demo

A review of `eval/papers/acl2023-short-110.pdf` against the IEEE guidelines (542 s, 17 LLM calls, local llama3 with the reranker on). This demo run used the stricter comment rule (every strength and suggestion also needs a verbatim quote, and generic praise is rejected), which was added after the measured eval runs, so its comments are not directly comparable with the evaluation below.

**The app after a review.** The sidebar shows Ollama, the three guideline indexes and the reranker; the header names the local model and the selected venue.

![The app after a review: sidebar status badges, venue picker, upload and the Review button](docs/img/01-overview.png)

**Progress.** The planner's tasks and each finished step appear in a list while the review runs.

![Review in progress: the planned section tasks with their checklist items](docs/img/02-progress.png)

**Summary.** Weighted scores per category and a chart of passed, failed, unverified and not-applicable checks.

![Summary tab: score cards per category and a stacked chart of check verdicts](docs/img/03-summary.png)

**Judge flags and review plan.** Rule-based flags (none here), the rule-based plan, and how many comments validation rejected.

![Judge flags, the review plan per section and the rejected-comment counts](docs/img/04-review-plan.png)

**Checks.** Every check with its verdict, rationale, the quote found in the paper and the guideline it comes from.

![Checks tab: check ids, verdict badges, rationale, evidence quotes and guideline sources](docs/img/05-checks.png)

**Section comments.** Each comment has a kind badge and a verbatim quote from the section, and may cite a guideline passage.

![Section comments: strengths and suggestions with their quotes from the abstract](docs/img/06-comments.png)

## What it does

You give it a paper (PDF, DOCX, TXT or Markdown) and a venue. It splits the paper into sections and plans one review task per section, each with the checklist items that apply to that section. For every section it retrieves the most relevant guideline passages and asks llama3 for strengths, weaknesses and suggestions, plus a verdict on each planned checklist item. Every comment (strength, weakness or suggestion) must quote the paper verbatim, and generic praise is rejected; a comment may cite a retrieved guideline passage. Every "pass" verdict must quote text that is found in the section, or it is rejected and the check counts as unverified. Deterministic checks run in Python: the abstract word limit, required sections, front-matter labels such as keywords, a minimum number of references, and for ARR no acknowledgments section in the review version. A deterministic judge then flags contradictions and duplicates across sections, and the score is computed from the validated verdicts only. The model never produces a number.

## How it works

The graph below is generated from the code by `python scripts/export_mermaid.py` (a test fails if it is out of date).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parse(parse)
	plan(plan)
	review_section(review_section)
	compliance(compliance)
	judge(judge)
	aggregate(aggregate)
	report(report)
	__end__([<p>__end__</p>]):::last
	__start__ --> parse;
	aggregate --> report;
	compliance --> judge;
	judge --> aggregate;
	parse --> plan;
	plan -.-> compliance;
	plan -.-> review_section;
	review_section --> compliance;
	report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Node | What it does | LLM calls |
|---|---|---|
| `parse` | Extracts text (pymupdf4llm for PDF, python-docx for DOCX) and finds sections with heading heuristics; also parses the references. | none |
| `plan` | The **rule-based planner**: drops references and the author checklist, splits sections longer than the token budget (2,500 tokens) into parts, and makes one task per part: `SectionTask(section, venue, check_ids)`, where the checklist's `applies_to` field decides the checks. Each planned task is streamed as a progress line and listed in the report's "Review plan" table. | none |
| `review_section` | One worker per planned task, started with LangGraph `Send` (map-reduce, results merged by reducers). Retrieval runs first, outside the LLM lock: FAISS top 20 by cosine similarity, reordered by a cross-encoder, top 4 kept. Then, holding the LLM lock, it sends one review call and the compliance checks in batches of at most 4 per call. Output is validated (quotes found in the section, cited chunk ids among the retrieved ones) with one retry on invalid output. Timeouts and dropped connections re-run the section (LangGraph `RetryPolicy`); an optional fallback model takes the last attempt; after that the section is marked failed and the run continues. | yes |
| `compliance` | Runs the deterministic checks and merges each LLM check's per-section verdicts into one result (pass, fail, n/a or unverified). | none |
| `judge` | Deterministic flags: a check that passes in one section and fails in another, the same weakness raised in two sections, failed sections, and sections reviewed by the fallback model. The judge only adds flags to the report; it never changes the score. | none |
| `aggregate` | Computes the score (see [Scoring](#scoring)). | none |
| `report` | Writes the Markdown and JSON report. | none |

**Parallelism, honestly:** the section workers are real parallel graph branches (`max_concurrency=2`), but Ollama on a 4 GB GPU serves one request at a time, so all LLM work is serialized by a lock. What runs in parallel is retrieval and reranking (on the CPU) while another section holds the lock. The report shows, per step, the time spent holding the lock, the retrieval time and the time spent waiting for the lock.

**Interfaces:** `python run_app.py` starts the Streamlit app: pick a venue, upload a paper, press Review, and watch one progress line per planned task and finished section. Results appear in four tabs (Summary with score cards, judge flags and the review plan; Checks; Section comments; Downloads). `python -m src.cli review` does the same from the command line and prints a timing table.

## Guideline corpus

Three venues, each with a checklist in `data/guidelines/checklists/<venue>.yaml`:

| Venue | Checklist items | of which LLM-judged | of which deterministic |
|---|---|---|---|
| IEEE conference | 19 | 11 | 8 |
| ACM conference | 9 | 5 | 4 |
| ACL Rolling Review (ARR) | 18 | 13 | 5 |

The checklists are paraphrased from the official author pages listed in each file's `sources`. They were AI-drafted and reviewed by the author (each file's `drafted_note` gives the dates). Every item carries its source URL and section. ARR checks assume an anonymized review version; camera-ready papers will fail anonymity checks by design.

**Adding the official documents (optional).** The official pages are copyrighted by their publishers (IEEE, ACM, ACL), so they are not in this repository: `data/guidelines/raw/` is gitignored except for its README. Without them, retrieval uses only the paraphrased checklists. With them, the index also holds passages from the official pages, and a test checks that no checklist rule copies 8 or more words verbatim.

```powershell
python scripts\guideline_sources.py          # what to save, and where
# save each page as .md, .txt or .pdf under data\guidelines\raw\<venue>\
python scripts\build_index.py --venue all    # rebuild the indexes
```

The app and the CLI refuse an index that is out of date with the checklists or raw files and print the rebuild command. With the author's local copies the indexes hold 39 (IEEE), 114 (ACM) and 75 (ARR) chunks.

## Scoring

For each category and overall: **score = 100 × passed weight / applicable weight**, where applicable weight = passed weight + failed weight. Checks that are `n/a` (not applicable) or `unverified` (the model's answer was invalid, or it passed without a quote found in the paper) are excluded from both and listed separately in the report. If nothing is applicable the score is shown as n/a. Judge flags do not change the score.

## Run on Windows

1. Install [Ollama](https://ollama.com), then `ollama pull llama3`.
2. Create a Python 3.12 virtual environment and activate it:
   ```powershell
   py -3.12 -m venv venv
   venv\Scripts\activate
   ```
3. Install the CPU-only torch build first (it keeps the GPU free for Ollama), then the rest:
   ```powershell
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
   Measured on the author's laptop (Python 3.12.2): torch 2.15.0+cpu was a 126.6 MB download, 514 MB installed, 180.6 s; the rest of the requirements took 542.2 s.
4. Build the guideline indexes. The first run downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB); the first review also downloads the reranker `cross-encoder/ms-marco-MiniLM-L6-v2`.
   ```powershell
   python scripts\build_index.py --venue all
   ```
5. Check the setup, then run the app or the CLI:
   ```powershell
   python -m src.cli doctor
   python run_app.py
   python -m src.cli review paper.pdf --venue arr --out-md report.md --out-json report.json
   ```

CLI exit codes: 0 ok, 2 bad input, 3 Ollama unavailable, 4 guideline index missing or out of date.

Settings (environment variables): `REVIEWER_MODEL` (default `llama3`), `REVIEWER_OLLAMA_URL` (default `http://localhost:11434`), `REVIEWER_FALLBACK_MODEL` (off by default; for example `qwen2.5:7b`), `REVIEWER_RERANKER_MODEL` (default `cross-encoder/ms-marco-MiniLM-L6-v2`; `none` turns reranking off). Each Ollama request times out after 600 s.

## Tests

```powershell
python -m pytest -m "not ollama"    # everything that needs no running model (fakes for the LLM)
python -m pytest -m ollama          # real llama3 integration tests; skipped when Ollama is down
```

## Evaluation

All numbers below are read from the named results files; tests check that the README matches them. The samples are small, so read them as indications, not rates.

### Paper eval: expected issues found

`python -m eval.run_eval` reviews each paper and matches the raised issues against owner-verified expected issues in `eval/expected_issues.yaml`.

| Run | Model | Code | Matching | Found | Missed | Extra | Results file |
|---|---|---|---|---|---|---|---|
| Baseline | llama3 | `afe48d9` | strict | 2 | 9 | 51 | `eval/results/2026-12-05T1129_llama3.json` |
| Baseline, rematched | llama3 | `afe48d9` (matched at `9e33034`) | stemmed | 3 | 8 | 50 | `eval/results/2026-12-05T1129_llama3_rematch.json` |
| After Improvements 2–4 | llama3 | `9e33034` | stemmed | 2 | 9 | 42 | `eval/results/2026-12-05T1311_llama3.json` |
| Model comparison | qwen2.5:7b | `f5c8dc5` | stemmed | 0 | 11 | 76 | `eval/results/2026-12-05T1630_qwen2.5-7b.json` |
| With the cross-encoder reranker | llama3 | `f28bdf3` | stemmed | 2 | 9 | 28 | `eval/results/2026-12-05T2000_llama3.json` |

All runs: n = 4 papers (ACL 2023 short papers, CC BY 4.0, venue ARR), 11 owner-verified expected issues. Expected issues: AI-assisted drafting, each verified by the author (Vinit Kumar) against the paper. Paper 1 (`2023.acl-short.1`) was also used during development.

These runs used the earlier comment rule, under which only weaknesses needed a verbatim quote from the section. Since 2026-12-06, strengths and suggestions also need a verbatim quote, and generic praise or suggestions to add a section the paper already has are rejected. Headings that start with a section name (for example "Introduction and Related Work") are now classed by that name. New runs are therefore not directly comparable with the table.

With the reranker on (newest run, `eval/results/2026-12-05T2000_llama3.json`, n = 4 papers) compared with the previous llama3 run: the found count stayed at 2 of 11, but the found set changed. It gained `p20-limitations-scope` and lost `p110-dataset-licence`: the licence check is now wrongly `not_applicable` ("No artifacts are used or released"), though the paper releases a dataset. Extra (unmatched) issues fell by a third, from 42 to 28. The judge flagged 2–3 contradictions per paper. No section failed and no fallback model was used.

### Retrieval eval: does the right guideline passage come back?

`python -m eval.retrieval.run_retrieval_eval [--reranker MODEL_ID]` runs 30 queries (10 per venue: 7 plain questions and 3 excerpts of eval-paper sections, which is how the reviewer actually queries) against the indexes, with no LLM. Questions file: `eval/retrieval/questions.yaml`. AI-drafted from the guideline chunks, owner-verified. The drafter saw the chunks, so hit rates may be optimistic.

Before → after adding the cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L6-v2` over the FAISS top 20), same 30 queries; files `eval/results/retrieval_2026-12-05T1940_no-reranker.json` → `eval/results/retrieval_2026-12-05T1941_reranker.json`:

| Queries | n | hit@1 | hit@3 | hit@4 | MRR |
|---|---|---|---|---|---|
| Overall | 30 | 0.533 → 0.667 | 0.800 → 0.900 | 0.833 → 0.900 | 0.675 → 0.778 |
| Section excerpts | 9 | 0.000 → 0.556 | 0.333 → 0.778 | 0.444 → 0.778 | 0.194 → 0.667 |
| Plain questions | 21 | 0.762 → 0.714 | 1.000 → 0.952 | 1.000 → 0.952 | 0.881 → 0.825 |
| IEEE | 10 | 0.500 → 0.800 | 0.800 → 1.000 | 0.800 → 1.000 | 0.650 → 0.900 |
| ACM | 10 | 0.500 → 0.600 | 0.800 → 0.800 | 0.900 → 0.800 | 0.675 → 0.700 |
| ARR | 10 | 0.600 → 0.600 | 0.800 → 0.900 | 0.800 → 0.900 | 0.700 → 0.733 |

The reranker helps most on section excerpts and costs a little on plain questions; two queries that hit before now miss. Mean search time per query on the CPU rose from 0.012 s to 0.585 s. On this basis the reranker is on by default.

### Citation faithfulness: does the cited passage support the comment?

30 (review comment, cited guideline passage) pairs from the saved paper-eval reports: all 19 llama3 comment citations plus a seeded random 11 of the 50 from qwen2.5:7b. Each pair is labelled supports, partly or does_not_support, with the model hidden while labelling (`eval/retrieval/faithfulness.yaml`). The first-pass labels were suggested by Claude in the chat app, blind to the model, and the author reviewed each one. Counts per model (`eval/results/faithfulness_2026-12-05T1956.json`), not pooled:

| Model | n | supports | partly | does_not_support |
|---|---|---|---|---|
| llama3 | 19 | 11 | 6 | 2 |
| qwen2.5:7b | 11 | 2 | 5 | 4 |

These pairs come from runs without the reranker.

## Performance

Hardware: i7-12700H, 15.7 GB RAM, RTX 3050 Laptop GPU with 4 GB VRAM; llama3 (4.66 GB) partly offloads to the CPU. Temperature 0, seed 42, context 8,192 tokens. Each row is one review of one paper (n = 1 per row).

| Source | Paper | Code | Section tasks | Time | LLM calls |
|---|---|---|---|---|---|
| A14 checkpoint, run 3 | acl2023-short-1 | `6fb1bda` | 9 | 768.5 s wall clock (steps 768.3 s + overhead 0.2 s) | 22 |
| B1 integration test | `tests/fixtures/mini_paper.md` | | | 363.0 s wall clock | 13 |
| Eval run `2026-12-05T1311_llama3` | acl2023-short-1 | `9e33034` | 11 | 877.3 s (sum of steps) | 25 |
| Eval run `2026-12-05T1311_llama3` | acl2023-short-20 | `9e33034` | 11 | 1856.0 s (sum of steps) | 23 |
| Eval run `2026-12-05T1311_llama3` | acl2023-short-60 | `9e33034` | 11 | 1029.7 s (sum of steps) | 21 |
| Eval run `2026-12-05T1311_llama3` | acl2023-short-110 | `9e33034` | 9 | 855.2 s (sum of steps) | 19 |
| Eval run `2026-12-05T2000_llama3` (reranker on) | acl2023-short-110 | `f28bdf3` | 9 | 624.4 s (sum of steps) | 19 |

The eval runner does not record a wall clock per paper, so those rows give the sum of steps (time holding the LLM lock plus the other nodes); the CLI runs show that scheduling overhead is about 0.2 s. In the reranker run, acl2023-short-110 spent 18.0 s in total on retrieval and reranking across its 9 tasks (at most 3.1 s for one task), outside the LLM lock, and its tasks spent 574.5 s in total waiting for the lock while another task held it. Waits overlap other work, so they are not added to the time.

The other three papers of the reranker run (acl2023-short-1, -20 and -60) are not shown: another GPU-heavy program was running on the laptop during them, so their timings are not representative. No timeouts, retries, fallbacks or failed sections occurred in that run.

## Limitations

- No OCR: scanned PDFs without a text layer are refused.
- Section detection uses heading heuristics and can mislabel unusual layouts.
- Page limits are not checked.
- llama3 8B verdicts can be wrong; the eval above finds 2–3 of 11 expected issues.
- Quote verification checks that a quote exists in the paper, not that it supports the verdict.
- Small corpus: a few official pages per venue plus the paraphrased checklists.
- English only.
- One venue per run.
- ARR's AI-use disclosure is not checkable from the review version of a paper.
- The ARR corpus copy of the Responsible NLP checklist omits the guidance text under D1–D5 (only the questions were saved), so annotator-related retrieval has a single matching chunk (affects arr-q07).
- LLM work is serialized on one GPU; only retrieval overlaps it.
- The evaluations are small (4 papers, 30 retrieval queries, 30 citation pairs), and the reranker's effect on reviews was measured on one run.

## Licence and credits

The code is under the MIT licence (see `LICENSE`, copyright 2026 Vinit Kumar). That licence covers the code only:

- The papers in `eval/papers/` are CC BY 4.0 by their authors (see `eval/papers/SOURCES.md`).
- The official guideline texts are not redistributed here; the checklists paraphrase them and cite their sources.
- The Inter font in `src/ui/static/fonts/` is under the SIL Open Font License 1.1 (`Inter-OFL.txt`). The app serves it locally, so the browser fetches nothing from the internet.

- Models: Meta Llama 3 (via Ollama, Meta Llama 3 Community License); `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0).
- Libraries: LangGraph, LangChain Ollama, sentence-transformers, FAISS, Streamlit, PyMuPDF / pymupdf4llm, python-docx, Pydantic.
- Eval papers: four ACL 2023 short papers from the ACL Anthology, CC BY 4.0 (see `eval/papers/SOURCES.md`).
- Guidelines: paraphrased from public author pages of IEEE, ACM and ACL; the official texts remain their publishers' and are not redistributed here.
