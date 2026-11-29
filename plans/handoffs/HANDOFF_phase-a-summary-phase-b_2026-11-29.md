# Phase A (RAG + LangGraph reviewer, CLI) done; A14 fixes landed; Phase B ready to start

**Date:** 2026-11-29
**Status:** COMPLETED (Phase A + Risks #11 fixes + Phase B tasks B1–B3) · **B4 (OWNER ONLY) next**; see "Update: Phase B round"
**Bead(s):** none (no `bd` on this machine)
**Epic:** RAG + LangGraph upgrade, `docs/plans/2026-11-29-rag-langgraph-upgrade.md`
**Chain:** `standalone-a79a248c` seq `1`
**Parent:** none, first in chain
**Prior chain:** none, first in chain

---

## Reference Documents

- `docs/plans/2026-11-29-rag-langgraph-upgrade.md`: **the** source of truth. Tasks 0–C6 with Interfaces blocks, Global Constraints, Deletion list, **Decision log** (new, just above "Risks & open questions"), Risks #1–#11, owner open questions.
- `~/.claude/RTK.md`: command output is condensed. `rtk bypass <cmd>` gives raw output (needed for `grep -a` on Ollama's log).
- No CLAUDE.md in the repo.

## The Goal

Replace the old multi-agent Streamlit reviewer with a local, traceable reviewer. It reads a paper (PDF/DOCX/TXT), splits it into sections, and retrieves venue guidelines (IEEE / ACM / ARR) from a per-venue FAISS index (MiniLM, CPU). It reviews each section with llama3 8B on Ollama through a LangGraph `Send` fan-out, one section at a time, and scores a paraphrased, owner-reviewed checklist. Every score must trace to a check, a verbatim paper quote, and a guideline chunk id. No paid APIs, no invented numbers, no `time.sleep` in `src/`. Phase A ends with a CLI (done). Phase B adds a real-model integration test and an owner-run eval. Phase C adds the single Streamlit app, deletions, an honest README with generated Mermaid, and a demo.

## Phase A Summary

Phase A = Tasks 0 and A1–A14, all on branch `upgrade/rag-langgraph` (not pushed, no PR).

- **Task 0 to A13**: committed in an earlier session (commits `49deef0` … `2ac74d6`; see the commit table below). This session did not revisit them.
- **A14 Step 1**: `python -m pytest -m "not ollama" -q` gave 130 passed, 1 xfailed (before the fixes); now **146 passed, 1 xfailed**. The xfail is `test_no_sleep_in_src` (old `src/agents`, `src/ui` still sleep; removed in C3).
- **A14 Step 2**: `python -m src.cli doctor` first showed the ACM index **stale**, after the owner trimmed `data/guidelines/raw/acm/human-participants-policy.txt`. Rebuilt, now all OK: ieee 39 chunks, **acm 114 chunks (105 official), fingerprint `7c4828a458c4`**, arr 75 chunks. Embeddings on CPU (torch 2.15.0+cpu).
- **A14 Step 3**: real runs on `eval/papers/acl2023-short-1.pdf --venue arr`, before and after the six owner-approved fixes. Numbers are in Evidence and in the plan's Decision log.
- **A14 Step 4**: errors were noted in Risks #11 and *not acted on*. `report.md`/`report.json` are already gitignored (`.gitignore:54-55`).
- **Owner-approved fixes 1–6**: each test-first, one commit each, each logged in the Decision log.

## Update: Risks #11 round (later on 2026-11-29)

The owner decided Risks #11: (a) yes, (b) yes, (c) yes, plus harden quote matching; (d) not now. Each was done test-first, committed separately and logged in the Decision log. Then A14 Step 3 was rerun with llama3.

| | Run 1: before (`2ac74d6`) | Run 2: fixes 1–6 (`07388e9`) | Run 3: + #11 a/b/c + quotes (`6fb1bda`) |
|---|---|---|---|
| Wall clock | 761.6 s | 751.9 s | 768.5 s (steps 768.3 + overhead 0.2) |
| LLM calls | 25 (Ollama log) | 27 (counter = Ollama log) | 22 (counter = Ollama log) |
| Pass / fail / unverified / n-a (18) | 5 / 2 / 11 / 0 | 4 / 2 / 12 / 0 | 9 / 3 / 5 / 1 |
| LLM checks only (13) | 1 / 1 / 11 / 0 | 0 / 1 / 12 / 0 | 5 / 2 / 5 / 1 |
| Overall score | 68.8 (11/16) | 64.3 (9/14) | 75.0 (18/24) |
| Compliance call failures | 5 whole-section | 7 batch calls | 0 |

- **No 4th column (llama3.1:8b):** the owner's condition was "if unverified is still more than half of the LLM checks". Run 3 has 5/13, so it was not pulled or run. The default model is still `llama3`.
- **Run-3 rejections (5, all per-verdict "quote not in section"):** 3 are the checklist **rule text copied back as the quote** (ARR-REPRO-03/04/05); 2 appear **nowhere in the paper** (ARR-ANON-03, ARR-REPRO-06; likely paraphrases). Checked by running `quote_in_text` against the full parsed paper and the rule text. Zero pass-without-quote rejections remained.
- **Caution:** more checks now resolve, but the quote check proves presence, not support. ARR-REPRO-01 (credit datasets/code with versions) passed on a quote about tokenization notation. The 75.0 is not evidence of correctness; B4's eval measures that.
- Run-3 per-section (s held lock / LLM calls): Front matter 53.5/2, Abstract 25.0/1, Intro 65.6/3, Methodology 158.0/4, Experiments 231.8/4, Related Work 90.6/3, Conclusion 48.4/2, Limitations 58.0/2, Acknowledgements 25.3/1, parse 12.0.

Commits in this round:

| Hash | Change |
|---|---|
| `e0d64a2` | (a) the pass-without-quote reason starts `verdict <ID>:`, so the retry message names each check |
| `a99a294` | (c) `normalize_chunk_id` strips whitespace and `[ ]` before the prefix rule |
| `896467c` | quote matching: NFKC, soft hyphens, wider quote/dash map, hyphen+line-break tried joined and kept; `tests/llm/test_quote_matching.py` (16 PDF-style cases, 7 failed before) |
| `6fb1bda` | (b) `CheckVerdict` order `check_id, paper_quote, verdict, guideline_chunk_id, rationale`; `paper_quote` **required**; quote-first rule + one synthetic example in the compliance system prompt |
| (this commit) | run 3 logged, Risks #11 marked mitigated, this handoff |

**Gotcha found in (b):** Ollama does **not** follow schema property order for optional fields. A real llama3 probe returned `check_id, verdict, guideline_chunk_id, rationale, paper_quote` while `paper_quote` had a default. Ollama emits required fields first. Making `paper_quote` required fixed it (re-probe: `check_id, paper_quote, verdict, …`). The probe script was a throwaway in the scratchpad: one `with_structured_output(ComplianceVerdicts, method="json_schema", include_raw=True)` call, reading the key order of `raw.content`.

**Quote normalization before this round** (the owner asked to see it): `_norm` = translate “ ” ‘ ’ – — → ASCII, `casefold()`, collapse whitespace. It lacked hyphenation joining, NFKC, soft-hyphen removal and other dash variants. `casefold` already expanded the `ﬁ` ligature, so that one case passed.

Tests now: **169 passed, 1 xfailed** (`-m "not ollama"`).

## Update: Phase B round (B1–B3 done, owner decisions applied; later on 2026-11-29)

Every task was done test-first, one commit per step, never pushed. Tests: **193 passed, 1 xfailed** (`-m "not ollama"`). With `-m ollama` and Ollama running: **5 passed**.

| Hash | Change |
|---|---|
| `edbabeb` | **B1:** `tests/fixtures/mini_paper.md` (synthetic, ~780 words, header comment says so) + `tests/integration/test_ollama_e2e.py`. A module fixture skips on `OllamaUnavailableError`, builds a real MiniLM ARR index in a tmp dir, and runs the graph with the real `make_llm`. Five structure-only tests; the timings table prints with `-s`. |
| `3994d65` | **B2:** `eval/matching.py`. Raised issues = failed checks + weakness comments (ref `"<label>: weakness N"`, section = the canonical name). Duplicate matches are allowed, and one raised issue can satisfy several expectations. 14 tests. |
| `d5437c7` | **B3:** `eval/run_eval.py` + templates (`expected_issues.yaml` with only the header, a commented example and `papers: []`; `SOURCES.md` with only the header; `results/.gitkeep`). |
| `ab837a0` | Owner decision: run only as **`python -m eval.run_eval`**. The script's `sys.path` line is gone, and the plan's commands are updated. Tests: run as a module via subprocess; no `sys.path` in the source. |
| `63dc9bf` | Owner decision: results are named **`eval/results/<YYYY-MM-DD>T<HHMM>_<model>.json`** (run start time), and a same-minute rerun gets `_2`, `_3`, so nothing is overwritten. The JSON gains `started_at`. The clock is the module's `_now()`, monkeypatched in tests. |
| `511052a` | Owner's `eval/papers/CHOSEN_PAPERS.md` + the four CC BY 4.0 PDFs committed (`acl2023-short-1/-20/-60/-110.pdf`). Claude downloaded 20/60/110 from aclanthology.org and checked each first-page title. Plan open question 1 marked decided. |
| (this commit) | this handoff update |

**B1 measured** (ARR, llama3, n = 1, i7-12700H / RTX 3050 4 GB): wall clock 363.0 s = steps 363.0 + overhead 0.0. 13 LLM calls. Front matter 45.9 s / 2 calls, Abstract 25.8 / 1, Introduction 43.0 / 2, Method 84.2 / 3, Experiments 103.0 / 3, Limitations 60.9 / 2. The skip path was checked with `REVIEWER_OLLAMA_URL=http://localhost:9`, not by stopping Ollama: "SKIPPED … Ollama is not running at http://localhost:9. Start it with: ollama serve".

**Owner-approved additions beyond the plan's B3 interface:** `--papers-dir` (default `eval/papers`; a paper's `file` is relative to it, so `private/x.pdf` works); exit 3 when Ollama is down and 4 when an index is missing or stale (same as the CLI); `:` and `/` in the model name become `-` in the file name; an expected issue's `section` may be a section name (`methods`, `front matter`) or a heading (`2 Method`). All papers are checked to exist before any review starts, and nothing is written on exit 2, 3 or 4.

**Gotcha:** the RTK hook mangles backslashes in heredocs *and* in `sed` expressions (`eval\run_eval` replacements silently did nothing). Use the Edit tool for any text with backslashes.

**Not done, on purpose:** `SOURCES.md` has no rows and `expected_issues.yaml` is still the empty template (both the owner's). The eval has not been run.

### B4: what the owner does

1. Add the four rows to `eval/papers/SOURCES.md` (`| file | title | source URL | licence | why allowed |`). `CHOSEN_PAPERS.md` has the details.
2. Write `eval/expected_issues.yaml` by hand: one entry per paper, `venue: arr`, `file:` = the name in `eval/papers/`. Each issue uses exactly one of:
   - `check_id:` an exact id from `data/guidelines/checklists/arr.yaml`. It counts as found only if that check **fails**. `unverified` or `not_applicable` doesn't count.
   - `section:` + `keywords: [...]`: found if a **weakness** comment on that section contains every keyword (case-insensitive). Only the comment text is searched, not its quote.
3. With Ollama running, from the repo root:
   ```powershell
   .\venv\Scripts\Activate.ps1
   python -m src.cli doctor
   python -m eval.run_eval
   ```
   An invalid YAML or a missing paper → exit 2 naming it. Results go to `eval/results/<date>T<HHMM>_llama3.json` and are never overwritten.
4. Commit `eval/expected_issues.yaml`, `eval/papers/SOURCES.md` and `eval/results/*.json` (the PDFs are already committed).

## Where We Are (as of the first round; see the update above for later changes)

- Branch `upgrade/rag-langgraph`, clean except untracked `eval/` (holds `eval/papers/acl2023-short-1.pdf`, placed by the owner; not committed, because B4 decides whether eval PDFs are committed, plan open question 1).
- Tests: **146 passed, 1 xfailed** (`-m "not ollama"`, ~20–45 s).
- `doctor`: all green. Ollama is up with `llama3`.
- Fix 1 (`10b456a`): `normalize_chunk_id()` in `src/llm/schemas.py` adds a missing `"<venue>:"` prefix when the prefixed id is allowed. Used by `normalize_review` / `normalize_verdicts` and inside `validate_review` / `split_verdicts`. The original models are not mutated (`model_copy`).
- Fix 2 (`9b522e8`): `split_verdicts(v, ctx) -> VerdictSplit(valid, invalid: dict[id, reason], ignored)`. `validate_verdicts` now raises `InvalidOutput` only when **no** verdict is usable, so the one retry in `structured_call` fires only for unparseable output or an all-invalid answer. `SectionOutcome.invalid_checks: dict[str, str]` is new. `compliance_node` builds "LLM output invalid for: <label> (<reason ≤160 chars>)" from `invalid_checks` only.
- Fix 3 (`ad573c5`): `Settings.max_checks_per_call = 4`, plus `batches(items, size)` in `section_worker.py`. `judge_section_checks` loops batches; a failed batch marks only its own ids invalid (reason "whole LLM answer unusable: …") and appends to `errors`. ARR Methods 7 checks → 4+3, Experiments 8 → 4+4. IEEE/ACM have ≤3 per section, so they're unaffected.
- Fix 4 (`2e1f174`): `NodeTiming` gains `lock_wait` and `llm_calls`. `review_section_node` measures `seconds` only inside `deps.llm_lock`, with retrieval moved inside the lock. `CountingLLM` (in `src/llm/client.py`) is applied automatically by `GraphDeps.__post_init__`. `timing_summary(timings, wall)` lives in `src/report.py`. The CLI prints step/lock-wait/LLM-call columns + sum + overhead + wall clock, and writes `report_json["run"]` and a closing "Wall clock: …" line in `report.md`.
- Fix 5 (`f063cfe`): `RuleBasedLLM(delay=…)` tracks `active` / `max_active`. `test_llm_work_is_sequential_per_section` asserts `max_active == 1`. A new guard test with `llm_lock=contextlib.nullcontext()` asserts `max_active == 2`, proving the probe sees overlap.
- Fix 6 (`07388e9`): C4's Limitations list now includes "quote verification checks that a quote exists in the paper, not that it supports the verdict", plus the ARR AI-disclosure line from Risks #10. C4 Step 1 gains `test_readme_states_quote_limitation`.
- Run log (`3d32515`): before/after table and Risks #11 in the plan.
- **What works:** end-to-end CLI on a real ACL paper in ~12.5 min. Call counting matches Ollama's log exactly (27/27). Step times add up to wall clock (overhead 0.2 s). Partial compliance answers are kept.
- **What doesn't (yet):** llama3 almost never gives a quote with "pass", so 12 of 13 ARR LLM checks end unverified. The score therefore rests mostly on 5 deterministic checks.

## What We Tried (Chronological)

1. **Resume via `--continue` with no conversation summary.** Found the place from `git log main..HEAD` against the plan's task list (A13 committed → A14 next). No memory files existed.
2. **A14 Step 2 `doctor`** reported ACM stale. Rebuilt with `python scripts/build_index.py --venue acm` (114 chunks, `7c4828a458c4`). The owner later asked for a rebuild after their trim fix. The trimmed file (mtime 13:54:57 IST) predates the first rebuild (16:56 IST), so the rebuild already used it. A second rebuild gave the **same** fingerprint `7c4828a458c4`. The "changed" proof is that doctor flagged the pre-trim index as stale. The old fingerprint isn't recoverable (`data/vector_store` is not tracked).
3. **ACM file check**: 12,142 bytes, no contact/cookie/copyright lines. **But** lines 3–4 still read `ACM Logo` / `HomePublicationsPolicies ACM Publications Policy…` (a breadcrumb menu remnant). Reported to the owner; not edited (the owner's raw file).
4. **Baseline run** (code `2ac74d6`): 761.6 s, 25 Ollama calls, score 68.8, 11 unverified. 5 sections lost the whole compliance answer to one bad verdict (pass without quote ×3, all ids missing ×1, unprefixed id ×1).
5. **Counting LLM calls for "before"**: the code had no counter, so I counted `POST "/api/chat"` lines in `%LOCALAPPDATA%\Ollama\server.log` (needs `rtk bypass grep -a`; plain grep treats it as binary). Calls cluster by timestamp per run.
6. **Fixes 1–6**, test-first. Two gotchas:
   - In the new section-worker tests, the shared `REVIEW` fixture quotes Methods text, so on the Experiments section the review failed quote validation, retried, and used up scripted responses ("ScriptedLLM ran out…" / `'ComplianceVerdicts' object has no attribute 'comments'`). Fixed by using `NO_COMMENTS = SectionReview(comments=[])` in those tests.
   - A bash heredoc containing Python with `\\n` escapes failed with "unexpected EOF while looking for matching `''", probably because the RTK hook rewrites commands. Workaround: write patch scripts to the scratchpad with Write, then run them.
7. **After run** (code `07388e9`): 751.9 s, 27 calls, score 64.3, 12 unverified. 6 of 7 failed batch calls returned pass-without-quote for every verdict even after the retry. 1 used a bracketed id `[arr:ARR-REPRO-04]`.
8. **Found after the run (not fixed):** `_verdict_problem()` returns "a pass verdict needs a paper_quote showing the evidence" **without the check id**, so the retry message doesn't say which check. Left as is so the measured code matches the logged numbers.

## Key Decisions

- **Decision log lives in the plan** (`## Decision log`, before Risks), because no separate log file existed. One dated entry per fix + one for the runs.
- **Retrieval moved inside the LLM lock** (fix 4) rather than kept outside and absorbed into "overhead". With retrieval inside, every step is serialized, so "steps + overhead = wall" is meaningful (overhead 0.2 s) and not a fudge. Cost: none measurable (retrieval is milliseconds on CPU).
- **Call counting via a `CountingLLM` wrapper in `GraphDeps.__post_init__`**, not inside `structured_call`. It counts real requests including retries, needs no signature changes, and passes attributes through via `__getattr__` so tests can still read `deps.llm.calls` / `.max_active`.
- **Duplicates make a check invalid**, not first-wins. This is the conservative choice. Ids the model wasn't asked about are *ignored* (not an error), but an answer with only such ids counts as all-invalid, so it retries.
- **`compliance_failed` kept** as an informational flag (any whole-call failure). `compliance_node` uses only `invalid_checks` (single source of truth).
- **Fix 6 placed in Task C4** (the README is rewritten there), backed by a C4 test, rather than editing the old README now.
- **Not done, on purpose:** no prompt changes, no model change (owner: "Do NOT change the model"), no bracket stripping, no fix for the reason-without-id defect. Each would change measured behaviour after the measurement; listed as options in Risks #11 for the owner.
- **Owner's raw ACM file not edited**, even though it has 2 breadcrumb lines.

## Evidence & Data

### Before/after (same command, same model, n = 1, one run each, i7-12700H / RTX 3050 4 GB)

| | Before (`2ac74d6`) | After (`07388e9`) |
|---|---|---|
| Wall clock | 761.6 s | 751.9 s (steps 751.6 + overhead 0.2) |
| LLM calls | 25 (Ollama log) | 27 (counter; Ollama log also 27) |
| Pass / fail / unverified / n-a (18 checks) | 5 / 2 / 11 / 0 | 4 / 2 / 12 / 0 |
| LLM checks only (13) | 1 / 1 / 11 / 0 | 0 / 1 / 12 / 0 |
| Deterministic (5) | 4 / 1 | 4 / 1 |
| Overall score | 68.8 (11/16) | 64.3 (9/14) |
| Sections with compliance error | 5 / 9 | 6 / 9 (7 batch calls) |

### After-run per-section timings (seconds held lock / lock wait / LLM calls)

| Section | s | wait | calls |
|---|---|---|---|
| parse | 11.4 | 0 | 0 |
| Front matter | 56.3 | 0.0 | 2 |
| Abstract | 56.9 | 56.3 | 2 |
| 1 Introduction | 74.2 | 56.9 | 3 |
| 2 Methodology | 172.3 | 74.2 | 6 |
| 3 Experiments | 156.4 | 172.3 | 3 |
| 4 Related Work | 85.3 | 156.4 | 4 |
| 5 Conclusion | 44.6 | 85.3 | 3 |
| Limitations | 71.2 | 44.6 | 3 |
| Acknowledgements | 23.1 | 71.2 | 1 |
| compliance / aggregate / report | 0.0 | 0 | 0 |
| **sum / overhead / wall** | **751.6 / 0.2 / 751.9** | 717.2 | 27 |

Per-LLM-call latency on this laptop: roughly 7–80 s (Ollama log), typically 20–45 s.

### Before-run section times (not additive; included only to show the fix-4 bug)

Front matter 110.9, Abstract 80.3, Intro 105.7, Methodology 271.7, Experiments 326.7 … These sum to more than the 761.6 s wall clock because each worker's time included waiting for the other's lock under `max_concurrency=2`.

### Failure reasons

- Before: `ARR-ANON-03 pass w/o quote` (Methodology); `missing verdicts for ['ARR-ETHICS-03','ARR-REPRO-01'…'-06']` (Experiments); `ARR-ANON-02 pass w/o quote` (Related Work); `guideline_chunk_id 'ARR-ETHICS-02' not listed` (Conclusion; fix 1 handles this now); `ARR-STRUCT-04 pass w/o quote` (Limitations).
- After: Introduction, Related Work, Conclusion, Limitations, and Methodology batch 1 all failed with "no usable verdict: a pass verdict needs a paper_quote…". Methodology batch 2 failed with `guideline_chunk_id '[arr:ARR-REPRO-04]'` (brackets). In Experiments, one verdict was invalid (pass w/o quote) and the rest were kept (per-verdict validation working).

### ARR LLM checks per section type (drives batching)

`methods 7, experiments 8, limitations 3, ethics 2`, others 1. IEEE max 3 (front_matter, abstract); ACM max 2.

### Ollama call counting

`rtk bypass grep -a "api/chat" "$LOCALAPPDATA/Ollama/server.log"`. Lines look like `[GIN] 2026/11/29 - 16:57:40 | 200 | 42.88s | 127.0.0.1 | POST "/api/chat"`. Runs: 13:41–13:52 (25 calls, older run, report overwritten), 16:57–17:09 (25, before), then 27 (after).

### Commits on this branch (main..HEAD, newest first)

| Hash | Summary |
|---|---|
| `3d32515` | docs(plan): log A14 before/after runs and the pass-without-quote risk |
| `07388e9` | docs(plan): README must state that quote checks prove presence, not support |
| `f063cfe` | test(graph): assert at most one LLM call in flight, with a guard that the probe sees overlap |
| `2e1f174` | fix(graph): time sections inside the LLM lock, report lock wait and LLM calls separately |
| `ad573c5` | feat(graph): judge compliance checks in batches of at most four per LLM call |
| `9b522e8` | fix(llm): validate each check verdict separately; retry only when none is usable |
| `10b456a` | fix(llm): add a missing venue prefix to cited chunk ids when unambiguous |
| `2ac74d6` | chore: ignore local CLI report outputs |
| `f5eaf96` | feat(cli): review and doctor commands with real stream progress (A13) |
| `72f0fec` | feat(graph): StateGraph with Send fan-out, v2 streaming (A12) |
| `30db3b6` | feat(graph): parse/split/compliance/aggregate/report nodes (A11) |
| `8e224a7` | feat(graph): state, deps and per-section review worker (A10) |
| `0838112` | feat(llm): section review and compliance prompts (A9) |
| `b1b0a9e` | feat(scoring): deterministic checks and traceable weighted score (A8) |
| `9dc8b66` | feat(llm): structured_call with json_schema output, one retry (A7) |
| `e2c111e` | feat(llm): pydantic output schemas with quote and citation validation (A6) |
| `a2feb09` | feat(rag): guideline corpus, MiniLM embedder, per-venue FAISS store (A5) |
| `0555af6` / `5cafb9c` / `74e838f` / `f8fc42a` | checklists ARR / ACM / IEEE + schema (A4) |
| `017237a` / `09a2079` / `4a86167` | parsing + config (A1–A3) |
| `b8d10c1` / `49deef0` / `3023c97` | Task 0 + plan |

## Code Analysis

- `structured_call(llm, schema, system, user, *, settings, validate)` (`src/llm/client.py`): refuses a prompt over `num_ctx − output_reserve` (8192 − 1024) estimated tokens (`ceil(len/3.5)`). It makes at most 2 attempts and appends "Your previous output was invalid: …" on retry. It raises `LLMOutputError(schema_name, last_error, raw_text)`. `httpx.ConnectError` becomes `OllamaUnavailableError`.
- `review_section_node` (`src/graph/section_worker.py`): wait for lock → retrieve (`top_k=4`, query = title + first 1500 chars) → `SectionReview` call → batched `ComplianceVerdicts` calls. Each batch shows retrieved passages plus each batch check's own `"<venue>:<ID>"` chunk.
- `merge_llm_verdicts` (`src/scoring/score.py`): any pass → pass; else any invalid section → unverified (rationale lists sections + reasons); else fail; else n/a; none → unverified "no matching section".
- Score = 100 × Σw(pass) / Σw(pass+fail). n/a and unverified are excluded.
- `RUN_CONFIG = {"max_concurrency": 2}` (`src/graph/build.py`): 1 deadlocks LangGraph 1.2.24 when streaming. The lock keeps LLM work sequential (now proven by the `max_active` test).
- `_verdict_problem()` in `schemas.py`: the pass-without-quote message lacks the `verdict <id>:` prefix (the defect noted above). The other two branches include it via `_check_quote`/`_check_chunk`.

## Files Changed (this session)

### Source code
- `src/llm/schemas.py`: `normalize_chunk_id`, `normalize_review`, `normalize_verdicts`, `VerdictSplit`, `_verdict_problem`, `split_verdicts`; `validate_verdicts` now raises only when none valid.
- `src/llm/client.py`: `CountingLLM`, `_CountingBound`.
- `src/graph/section_worker.py`: `batches`, `JudgedChecks`, `_judge_call`, batched `judge_section_checks`, rewritten `review_section_node` (lock-only timing, call counts).
- `src/graph/state.py`: `NodeTiming.lock_wait`, `.llm_calls`; `SectionOutcome.invalid_checks`.
- `src/graph/deps.py`: `GraphDeps.__post_init__` wraps the llm in `CountingLLM`.
- `src/graph/nodes.py`: `_short`; `compliance_node` uses `invalid_checks`.
- `src/config.py`: `max_checks_per_call = 4`.
- `src/report.py`: timings table columns, "Sum of steps" line, `timing_summary`.
- `src/cli.py`: new timings printout, `report_json["run"]`, wall-clock line in md.

### Tests
- `tests/llm/test_schemas.py`: normalization tests; per-verdict split tests (fabricated quote, unknown chunk, pass w/o quote, missing/extra, duplicate, raise-only-when-none-valid).
- `tests/graph/test_section_worker.py`: normalized ids, one invalid verdict, retry when all invalid, whole-output failure, batches, batch isolation, call counts incl. retries, lock-wait exclusion.
- `tests/graph/test_nodes.py`: helper takes `invalid=`; reason in rationale; the other check still counts.
- `tests/graph/test_build.py`: `max_active == 1`, guard `== 2`, step times ≤ wall, summary adds up.
- `tests/test_cli.py`: stdout has "wall clock"/"lock wait"; json `run` keys.
- `tests/test_config.py`: default 4 checks per call.
- `tests/fakes.py`: `RuleBasedLLM(delay)`, `active`, `max_active`.

### Docs
- `docs/plans/2026-11-29-rag-langgraph-upgrade.md`: Decision log (7 entries), Risks #11, C4 limitations + test.

### Data (local, gitignored)
- `data/vector_store/acm/*`: rebuilt, fingerprint `7c4828a458c4…`.
- `report.md`, `report.json`: from the **after** run (gitignored).

## User Feedback & Preferences

- "Approved fixes (test-first, one commit each, log each in the decision log)": followed.
- "Do NOT change the model.": `llama3` unchanged; a smaller model is an owner-only call (plan open question 2).
- The owner trims raw guideline docs themselves ("my first save wrote a stale copy — fixed now"), so don't edit their raw files; report leftovers instead.
- Wants measured before/after numbers kept in the decision log, not just shown in chat.
- "Then write the Phase A summary and the Phase B handoff, and stop." Don't start Phase B.
- Risks #11 round: "(a) Yes … (c) Yes … (b) Yes … (d) Not now. Test-first, one commit each, log in the decision log."
- "(b) … add one short generic example to the compliance prompt (synthetic text, not from any real paper)", with the exact instruction "find the quote first; if you cannot quote supporting text, the verdict is fail or not_applicable, never pass."
- "If it's already normalized, show me the code." The owner wants to see existing code instead of a claim.
- "Do not switch the default model; I'll decide." A comparison model goes only through the `REVIEWER_MODEL` setting, and only when the stated condition is met.
- "Update the handoff with the results, commit the handoff file, and stop."
- From the plan (owner decisions): user picks the venue (no recommender); checklists AI-drafted then owner-reviewed; B4 is OWNER ONLY (the implementer must not choose papers or write `expected_issues.yaml`); README numbers only from measured runs with hardware and n.

## Where We're Going (Phase B handoff)

0. ~~Owner decision on Risks #11~~: **done** ((a), (b), (c) + quote matching; (d) deferred). The default model stays `llama3`; the owner decides any switch. Still optional: ask the owner to delete the 2 breadcrumb lines in the ACM raw file, then rebuild ACM.
1. ~~B1~~ **done** (`edbabeb`). See "Update: Phase B round" below.
2. ~~B2~~ **done** (`3994d65`).
3. ~~B3~~ **done** (`d5437c7`, then `ab837a0` and `63dc9bf` after the owner's decisions).
4. **B4: OWNER ONLY, next.** The four papers are committed (`511052a`). The owner fills in the `SOURCES.md` rows and writes `expected_issues.yaml`, then runs `python -m eval.run_eval` (steps in "B4: what the owner does" below). The implementer touches none of it.
5. Then Phase C (C1 progress adapter → C2 Streamlit app → C3 deletions, which needs owner approval → C4 README → C5 demo).

## Risks & Blockers

- **Risks #11:** mitigated (unverified LLM checks 12/13 → 5/13). The remaining rejections are rule text quoted as evidence and paraphrased quotes, both rejected correctly. The new risk is the other direction: weak-but-real quotes now pass (ARR-REPRO-01 example). B4's eval is the only measure of verdict correctness.
- **B1 fakes:** `CheckVerdict.paper_quote` is now required, so any new fake or fixture must pass `paper_quote=""` explicitly.
- **Speed (Risks #1):** ~12.5 min per short paper; 27 calls at 7–80 s each. B1 on the mini paper took 363.0 s (13 calls). The four-paper eval should take roughly 45–60 min (estimate from the A14 paper, not measured).
- **n = 1:** the 68.8 → 64.3 difference is not meaningful. The prompts changed (batching), so outputs differ even at temperature 0.
- **RTK hook:** heredocs with escaped Python sometimes fail to parse. Use the Write tool + `python script.py`.

## Open Questions

- ~~Risks #11 options~~: answered (a/b/c yes, d not now). Open: should the README's Performance section quote run 3 (the code that ships), or wait for B1 timings? The plan allows A14/B1 numbers with hardware and n.
- Does the owner want to try `llama3.1:8b` anyway? The conditional run wasn't triggered, so there's no data on it.
- ~~Commit eval PDFs or keep them local (plan open question 1)?~~ Answered: commit them (done, `511052a`).
- Should the ACM breadcrumb lines (`ACM Logo`, `HomePublicationsPolicies…`) be removed?

## Quick Start for Next Session

```bash
# Reference
docs/plans/2026-11-29-rag-langgraph-upgrade.md   # Decision log + Risks #11 + Task B1-B4

# Key files
src/graph/section_worker.py   src/llm/schemas.py   src/llm/client.py   src/graph/nodes.py   src/llm/prompts.py

# Verify current state (venv)
source venv/Scripts/activate
python -m pytest -m "not ollama" -q      # expect 193 passed, 1 xfailed
python -m pytest -m ollama -v -s         # real llama3, ~6 min; skips if Ollama is down
python -m src.cli doctor                 # expect all [ok]
python -m eval.run_eval                  # exit 2 until the owner writes expected_issues.yaml

# Next action
# B4 is the OWNER's. After B4 is committed: Phase C, Task C1 (progress adapter).
```
