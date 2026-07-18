# ICETAI Manuscript Closeout — Findings & Results Report

**Date:** 2026-07-18
**Scope:** Final close-out pass on the ICETAI manuscript against the sealed,
frozen 12-stage deterministic pipeline. No frozen decision, model, or pipeline
code was touched. All paper edits limited to two disclosed sentences plus the
previously-approved figure insertions.

**Discipline note:** every number below was read from the sealed JSON artifacts
and re-verified; nothing is quoted from memory. Where a check could fail, the
literal evidence is shown, not a summary.

---

## 0. Proof-of-read (source-of-truth documents)

- **`PROTOCOL.md` (v1.0, FROZEN)** — read in full. 12 stages, 5 RQs. Frozen rules
  honored: no methodology change after seeing results; Stage 5/6 tie-breaks fixed
  in advance; Stage 9 bootstrap 1,000-resample 95% CI is *the* headline (not CV,
  not tuned dev score); Stage 11 error analysis descriptive-only; "What We Will
  NOT Do" (no fabricated metrics, no test-set tuning, no post-hoc tie-break edits).
- **`results/protocol_changelog.md`** — read in full. Anchors relied on: Stage 6
  froze Linear (LogisticRegression); 2026-07-14 post-Check-2 ruling kept Linear
  despite the non-significant S19 tree tie (p=0.695) on stability + explainability,
  with a pre-commitment not to reopen after Stage 9; V1-as-lead formalized
  post-results and disclosed against-interest (V2 avg 0.5095 > V1 0.5065); RQ1
  prediction "pre-specified in protocol"; sentinel invariance delta exactly 0.0;
  RQ2 SHAP grouping addendum — sum primary, no single winning dimension,
  Efficiency most consistently top-ranked, instability framed via collinearity.

---

## 1. Verbatim Table 1 check — PASS

**Stale-draft episode (disclosed):** the file first placed in Downloads was the
stale first draft (28,995 bytes, reconstructed Table 1). It was flagged and
rejected, not used. Work proceeded only on the genuinely corrected file
(105,713 bytes).

Result on the corrected draft:
- All 12 frozen features match `results/features/feature_dictionary.json` +
  `results/metrics/stage6_model_selection.json` — names, dimensions (2/3/3/3),
  verbatim definitions, frozen order.
- `solved_any` correctly left unassigned to any dimension.
- The old editorial "verify before submission" note is gone.
- Table 5 shows the four exact per-cell gaps: **+0.011, −0.017, −0.032, −0.011**.
- Figure 1 (bootstrap CI plot) embedded.

---

## 2. Figures — inserted + PDF-verified

Built `paper/ICETAI_paper_draft_final.docx` and `…_final.pdf` (14 pages, Word COM).

| Figure | Location | Caption anchor | Renders on |
|---|---|---|---|
| Figure 1 — bootstrap CI plot | §RQ4 | (pre-existing) | p9 |
| Figure 3 — grouped SHAP (F19+S19) | §5.4 | "Sum aggregation, in-sample…" | p10 |
| Figure 2 — confusion matrices (F19+S19) | §5.6 | "Within-semester 10-fold CV predictions of the frozen model" | p11 |

PNGs embedded byte-identical from `results/errors/` and `results/shap/`. Fixed a
latent media defect on the pre-existing Figure 1 (part named `…undefined` with no
Content-Types mapping → renamed `figure1_bootstrap_ci.png`).

Text-diff of the extracted docx confirms **only** the two patched paragraphs
(below) plus the approved figure insertions changed; net +1 paragraph.

---

## 3. Checklist — 10/10 PASS (two FAILs resolved from sealed artifacts)

Two items initially failed and were fixed by inserting one disclosed sentence
each, each value read verbatim from a sealed artifact.

**Patch (a) — §5.1 outcome-baseline Cohen's κ**
Source `results/metrics/outcome_baseline.json`:
- `results.F19.Tier1.Linear.cohen_kappa.mean = 0.05065523351171406`
- `results.S19.Tier1.Linear.cohen_kappa.mean = 0.13501410210107087`

Inserted sentence:
> "In chance-adjusted terms the same picture holds: the outcome-only baseline
> achieves Cohen's κ of only 0.051 (F19) and 0.135 (S19) — near-zero agreement
> beyond chance on F19."

**Patch (b) — numeric chance floors near Table 5**
Source `results/metrics/stage9_verification.json → 4_Chance_Baselines`:
- stratified-random: `0.3053595800524935` (S19, Exp A) / `0.3120724901980137` (F19, Exp B)
- majority-class: `0.16666666666666666` (S19) / `0.16691358024691358` (F19)

Inserted sentence:
> "For reference, the stratified-random chance floor is macro-F1 ≈ 0.305 (S19,
> Exp A) and 0.312 (F19, Exp B), and the majority-class floor ≈ 0.17 in both
> cohorts; all four cross-semester estimates sit far above both floors."

| # | Checklist item | Status |
|---|---|---|
| 1 | Nine mandatory disclosures in Limitations (incl. verbatim git-history + V1-lead ¶) | PASS |
| 2 | RQ2 declares NO single winner, four-method cross-tab, collinearity framing | PASS |
| 3 | V1 and V2 reported with equal prominence | PASS |
| 4 | Stage 11 labeled "within-semester CV" everywhere | PASS |
| 5 | Model selection phrased rank-based, not statistical superiority | PASS |
| 6 | Feature definitions sourced from dictionary | PASS |
| 7 | Kappa alongside macro-F1 for RQ1 and RQ4 | **PASS — was FAIL, fixed by patch (a)** |
| 8 | Chance floors cited numerically (≈0.305/0.312, ≈0.17) | **PASS — was FAIL, fixed by patch (b)** |
| 9 | Supplementary-material statement with evidence-log pointers | PASS |
| 10 | No PII / raw event logs / unblinded data in figures or tables | PASS |

---

## 4. Supplementary archive — `supplementary_archive.zip`

- **97 entries, 1,051,349 bytes.** Rebuilt after the closing changelog edit so it
  ships the final changelog (confirmed present inside the zip).
- **Included:** `src/` (28 stage scripts, no `__pycache__`), all 36
  `results/**/*.json`, all 20 `results/**/*.png` (EDA, confusion matrices, grouped
  SHAP), `PROTOCOL.md`, `README.md`, `results/protocol_changelog.md`,
  `results/audit_2026-07-15.md`, `requirements.txt` + `requirements-lock.txt`, both
  determinism scripts + committed logs, new `DATA_ACQUISITION.txt` (DataShop
  datasetId=3458), and the final paper `.docx` + `.pdf`.
- **Excluded:** `data/raw/**` (DUA — hard exclude); `data/processed/**` and the two
  de-identified label CSVs `results/labels/{f19,s19}_labels.csv` (SHA-256-hashed
  SubjectIDs + grades — excluded by decision).
- **Leak check** for `MainTable | Subject.csv | CodeStates | data/raw |
  data/processed | __pycache__ | .pyc | _labels.csv`: **NONE**.

**Open item for review:** the paper's reproducibility statement mentions
"de-identified processed features." The two label CSVs are de-identified
(hashed IDs) but currently excluded. Reversing that is a one-line rebuild if
fuller reproducibility of the de-identified tables is preferred.

---

## 5. Final determinism re-verification — sealed state confirmed

Fresh `.venv_final`, dependencies matched `requirements-lock.txt` exactly:
python 3.12.9, numpy 2.4.6, pandas 3.0.3, sklearn 1.9.0, xgboost 3.3.0,
lightgbm 4.6.0, shap 0.52.0.

- **Stages 1–3** (`determinism_stages123.sh`): every stage exit 0; byte-checks on
  label CSVs, `eda_summary.json`, `label_summary.json` all **identical**.
- **Stages 4–11 + addenda** (`determinism_rerun.sh`): every stage exit 0. The run
  left a **non-empty working-tree diff on 5 files**, which was verified
  **non-substantive** and then restored to sealed committed state via
  `git checkout`:

| File | Nature of diff | Parsed semantic-equality vs committed HEAD |
|---|---|---|
| `model_freeze_sanity.json` | key-order within `repro_addendum_2026-07-15` stamp | **TRUE** |
| `outcome_baseline.json` | key-order within `repro_addendum_2026-07-15` stamp | **TRUE** |
| `stage8_ablation.json` | key-order within `repro_addendum_2026-07-15` stamp | **TRUE** |
| `stage8b_dimension_standalone.json` | key-order within `repro_addendum_2026-07-15` stamp | **TRUE** |
| `protocol_changelog.md` | re-appended fresh-dated Stage 7–11 log lines | numbers identical to committed 2026-07-14 entries |

Changelog Stage 9 headline verified line-by-line (committed 2026-07-14 vs
re-appended 2026-07-18): identical to the digit —
`0.489 / 0.516 / 0.524 / 0.503`, same Boot means, same 95% CIs, same gaps. No
number in the appended block was absent from the committed file.

This repeats the previously-established Part A benign key-order/append pattern,
**re-proven with evidence at this final gate rather than assumed.** New evidence
logs: `determinism_stages123_final.log`, `determinism_rerun_final.log`.

**Verdict:** all reported metrics regenerate byte-identically at the value level
from raw data (seed 42); working tree restored to sealed committed state.

---

## 6. Changelog — closing entry appended

A `2026-07-18 — Manuscript closeout` entry was appended to
`results/protocol_changelog.md` documenting: the stale-draft episode, the
verbatim pass, figure insertion + PDF verification, both artifact-sourced patches
(with source keys/values), the `.undefined`→`.png` media fix, archive contents +
exclusions, and the determinism re-verification verdict.

---

## 7. Working-tree state (nothing committed — left for the user)

- **Tracked change:** `results/protocol_changelog.md` (the closing entry only).
- **New untracked artifacts:** `supplementary_archive.zip`,
  `paper/ICETAI_paper_draft_final.docx`, `paper/ICETAI_paper_draft_final.pdf`,
  `DATA_ACQUISITION.txt`, `determinism_stages123_final.log`,
  `determinism_rerun_final.log`, `.venv_final/`.

## 8. Remaining decision for the user

- **Label CSV inclusion:** confirm whether the two de-identified label CSVs stay
  excluded from the archive (current state) or should be added (one-line rebuild),
  given the repro statement's "de-identified processed features" wording.
