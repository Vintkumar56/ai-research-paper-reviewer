# Official guideline documents (local only)

This folder holds **your own local copies** of the official author-guideline pages that
the checklists in `data/guidelines/checklists/` were paraphrased from. They are
copyrighted by their publishers (IEEE, ACM, ACL), so everything here except this README
is **gitignored and must never be committed**.

They are optional: without them, retrieval uses only the committed paraphrased checklists.
With them, the search index also contains passages from the official pages, and
`tests/rag/test_real_checklists.py` checks that no checklist rule copies 8+ words verbatim.

## Steps

1. See what to save and where:

   ```powershell
   python scripts\guideline_sources.py
   ```

2. Open each URL in your browser and save the page text as `.md` or `.txt` (or the page
   as `.pdf`) at the path shown, e.g. `data/guidelines/raw/arr/formatting.md`.

3. Rebuild the indexes:

   ```powershell
   python scripts\build_index.py --venue all
   ```

Rebuild again whenever a checklist or a file in this folder changes; the app refuses to
use an out-of-date index and tells you this command.
