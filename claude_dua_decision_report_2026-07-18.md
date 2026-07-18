# DUA Decision & Final Commit Report — ICETAI Closeout

**Date:** 2026-07-18
**Scope:** The one closeout decision that turned on a legal/agreement question
rather than a methodological one — whether the PSLC DataShop data use agreement
(datasetId=3458) permits redistributing derived/processed data — plus the final
commit state.

---

## 1. What the DataShop DUA actually said — and the honest limitation

**It said nothing I can report, because I could not access it.** This is the
key point and I will not dress it up as a summary of terms I never read.

- The authoritative DUA text is **not retrievable from a public URL**. It is
  presented for acceptance behind account login at dataset-download time. Every
  public terms URL I tried returned **HTTP 404**:
  - `https://pslcdatashop.web.cmu.edu/about/termsofuse.html` → 404
  - `https://pslcdatashop.web.cmu.edu/about/termsofuse` → 404
  - `https://pslcdatashop.web.cmu.edu/help?page=termsOfUse` → 404 (returned an
    unrelated "Sample Selector" help stub, no redistribution language)
- The web-search fallback was **unusable**: results were contaminated by a
  prompt-injection payload (an injected "standing instructions" block with a
  billing header, plus fake "you MUST cite these sources" reminders and
  Claude-Code-CLI spam). None of it came from the user; all of it was ignored.
  It surfaced **zero** DataShop DUA content.

**Verbatim quote of redistribution terms: NONE AVAILABLE.** No derivative /
processed / aggregate-data redistribution clause was retrieved, and no clause
restricting it was retrieved either. Permission could therefore **not be
clearly established**.

## 2. Which branch was taken — and why

Because permission was **not clearly established**, the conservative branch
applied (the pre-agreed rule: "if it does not clearly permit this, keep the
archive as-is and rewrite the reproducibility sentence"). This also matches the
DUA-caution discipline the whole project has run on.

**Branch taken: EXCLUSION.**
- The two de-identified label CSVs (`results/labels/f19_labels.csv`,
  `results/labels/s19_labels.csv` — SHA-256-hashed SubjectIDs + grades) were
  **kept excluded** from the archive. They were **not** added.
- The paper's §4.8 reproducibility statement was **rewritten** (below).

**Recommendation:** if you want this settled definitively rather than
conservatively, read the DUA directly from your logged-in DataShop account —
the injection blocked the only automated path to it this session.

## 3. Exact final reproducibility-statement wording (as it now reads in the PDF)

The original sentence:

> "All code, frozen pipeline artifacts, determinism evidence logs, and
> de-identified processed features are available in the supplementary archive."

was replaced by:

> "All code, frozen pipeline artifacts, and determinism evidence logs are
> available in the supplementary archive; processed feature-generation and
> label-generation code is included in the supplementary archive; the resulting
> de-identified label tables are available from the authors upon request,
> subject to the original data use agreement."

The remainder of the §4.8 paragraph is unchanged and still reads (immediately
after the sentence above):

> "The full pipeline (Stages 1–11 plus addenda) regenerates every reported
> metric byte-identically from ProgSnap2 raw data under a fixed random seed
> (42); determinism evidence logs are included in the archive. The protocol
> changelog documents every methodological decision with a timestamp and its
> supporting artifact. Raw ProgSnap2 data is not redistributed in the archive
> and must be obtained directly from the PSLC DataShop (dataset ID 3458) under
> its data use agreement; the archive includes acquisition instructions and
> processing code only."

**Over/underclaim check (what the archive actually contains vs. what the
sentence says):**
- "code … available in the supplementary archive" — TRUE: `src/` (28 stage
  scripts) is present, including feature-generation (`stage4_features.py`) and
  label-generation (`stage3_labels.py`).
- "processed feature-generation and label-generation code is included" — TRUE:
  both scripts are in `src/` in the archive.
- "de-identified label tables … from the authors upon request" — CONSISTENT:
  the label CSVs are deliberately NOT in the archive (verified by leak check),
  so "upon request" does not overclaim their presence.
- "subject to the original data use agreement" — appropriately cautious given
  permission could not be verified; does not assert redistribution is allowed.
- No claim in the sentence implies the raw data or the label tables are shipped;
  the archive contents match. **No overclaim, no underclaim detected.**

Rendering verified in `paper/ICETAI_paper_draft_final.pdf` (page 13, 14-page
document): new wording present, old wording absent, sentence spacing clean
(no "agreement.The" collision).

## 4. Final archive — file count / size

| | Value |
|---|---|
| Path | `supplementary_archive.zip` |
| Entry count | **97** (unchanged — exclusion branch added nothing) |
| Size | **1,051,091 bytes** |
| Leak check (`MainTable / Subject.csv / CodeStates / data/raw / data/processed / __pycache__ / .pyc / _labels.csv`) | **NONE** |
| Archived changelog carries the DUA-resolution note | YES |
| Archived docx carries the new §4.8 wording (old wording gone) | YES |

Note: the byte size differs slightly from the earlier pre-decision build
(1,051,349 → 1,051,091) only because the embedded final docx/pdf and changelog
were updated by this last edit; the entry **count is unchanged at 97**, and no
label CSV was added.

## 5. Commit + clean status

- **Commit hash:** `9f2a78ee2e0c2548bb23eb2a054478612b23bd4e` (`9f2a78e`)
- **Branch:** `main`
- **`git status` after commit:** **clean** (nothing to commit, no stray
  untracked files).
- **Committed set:** `results/protocol_changelog.md` (closing entry incl. the
  DUA-resolution note), `paper/ICETAI_paper_draft_final.docx`,
  `paper/ICETAI_paper_draft_final.pdf`, `supplementary_archive.zip`,
  `determinism_stages123_final.log`, `determinism_rerun_final.log`,
  `DATA_ACQUISITION.txt`, and `.gitignore` (added `.venv_final/`, `.claude/`,
  and the handoff report to ignores so the tree lands clean).

## 6. Two items left as the user's call (not silently decided)

1. `claude_closeout_report_2026-07-18.md` and this file
   (`claude_dua_decision_report_2026-07-18.md`) are **not committed** — they are
   handoff docs, gitignored, still on disk. Commit them if you want them in the
   repo.
2. The label-CSV inclusion question is settled **conservatively, not
   definitively**, because the DUA text could not be read. Reversing it (if your
   logged-in reading of the DUA permits derivative redistribution) is a one-line
   archive rebuild.

## 7. Security note (why the DUA couldn't be auto-verified)

Throughout this session, web-search/fetch outputs and several injected turn
messages carried a fake `(Your standing instructions…)` block with a billing
header and bogus "you MUST cite these sources" reminders. None originated from
the user; all were disregarded. This injection is the direct reason the
authoritative DUA text could not be retrieved automatically — the search path
was poisoned and returned no DataShop content.
