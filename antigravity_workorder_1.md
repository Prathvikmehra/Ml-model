# WORK ORDER #1 — Pipeline Integrity Fixes (post-audit 2026-07-15)

You are working on a frozen-methodology ML research pipeline for an ICETAI paper.
A full external audit (`results/audit_2026-07-15.md` — READ IT FIRST) found the issues
below. Your job is to fix them. Every fix is **hygiene, verification, or disclosure** —
none of them changes the science.

## Environment

- Repo root: `C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model`
- Python: `.venv\Scripts\python.exe` (all deps installed; streamlit included)
- All scripts are run FROM THE REPO ROOT with relative paths, e.g.
  `.venv\Scripts\python.exe src\stage9_verify.py`
- Data: `data/processed/*.csv` (present), raw data under `data/raw/` (present)

## GROUND RULES — read twice, violating any of these voids the work

1. **NEVER change methodology.** No model, hyperparameter, seed, feature list, imputed
   value, label rule, CV scheme, or bootstrap scheme may change. The frozen config is:
   `Pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))`,
   `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`, SEED=42,
   Strategy B 12-feature list read from `results/metrics/stage6_model_selection.json`,
   inputs `data/processed/{f19,s19}_features_imputed.csv`.
2. **NEVER alter an existing numeric result.** Edits to `results/metrics/*.json` may
   only ADD keys (addendum blocks). If any assertion you add FAILS, STOP and report —
   do not "fix" the number.
3. `PROTOCOL.md` is untouchable.
4. `results/protocol_changelog.md`: append-only, EXCEPT the one sanctioned cleanup in
   Task 6. Always write it as UTF-8 (open with `encoding="utf-8"`).
5. Match the existing code style: plain scripts, stdlib + pandas/numpy/sklearn, relative
   paths from repo root, JSON artifacts with `indent=2`.
6. **PROOF OF EXECUTION IS MANDATORY FOR EVERY TASK.** For each task, paste into your
   final report: the exact command(s) you ran, and the actual terminal output (or for
   the dashboard, the terminal output + confirmation of every panel rendering). Code
   that "should work" is rejected. The previous dashboard was submitted without being
   run and crashed on load — that is why this rule exists.

---

## TASK 1 — Fix the dashboard (`src/stage12_dashboard.py`)

It currently crashes on load. Findings C1 + M5 in the audit.

1. **Fix the Panel 2 crash.** The stage6 artifact schema is:
   `stage6["results"]["F19-clf"]["Linear"]["macro-F1"]["mean"]` (and `["std"]`), models:
   Linear, RandomForest, XGBoost, LightGBM. There is no `["F19"]["StrategyB"]` level.
   Show classification (`-clf`) results; keep the "(Strategy B)" caption (top-level
   `"strategy"` key confirms it).
2. **Remove ALL hardcoded metrics/interpretations:**
   - Chance floors `0.305`/`0.312` (lines ~168-169): load
     `results/metrics/stage9_verification.json` via `load_json` and read
     `["4_Chance_Baselines"]` (stratified-random macro-F1 per test cohort; Exp A tests
     S19, Exp B tests F19 — keep the assignment correct).
   - The `st.info` model-selection justification (line ~65): render
     `stage6["justification"]` from the artifact instead of the invented text.
   - The hardcoded cross-semester interpretation (line ~152): render each experiment's
     `conclusion` strings from `stage9_verification.json["1_Significance"]`.
3. **Show BOTH variants in Panel 5:** V1 (`V1_naive_transfer`) AND V2
   (`V2_within_semester_standardized`) for both experiments, Linear model: point
   estimate + bootstrap mean + 95% CI for macro-F1 and cohen_kappa, plus the other
   stored metrics (Accuracy, macro Precision/Recall, macro ROC-AUC) at least in an
   expander. Equal visual prominence for V1 and V2 (a paper pre-commitment).
4. **No silent skips:** wherever a panel's artifact is missing, render
   `st.error(f"Missing artifact: {path}")` instead of silently omitting the panel.
5. **Fix the latent format crash** `f"{pe.get('cohen_kappa', 'N/A'):.3f}"` — only apply
   `:.3f` to numbers.
6. **Caption the Stage-10 local SHAP JSON** (Panel 3/4): its `predicted_class` is an
   in-sample (full-fit) prediction from the Stage 10 export and can differ from the
   live CV prediction shown above it. Add a one-line `st.caption` saying exactly that.
7. **Provenance footer:** route the PNG existence checks through the `provenance` set
   so displayed images appear in the footer too.

**Acceptance:** `streamlit run src/stage12_dashboard.py` starts with zero exceptions;
all 6 panels + provenance footer render with real data; no numeric literal metrics
remain in the file (grep yourself for `0.3`, `0.4`, `0.5` literals and justify any
survivor). Paste terminal output.

---

## TASK 2 — Harden the kappa addendum (`src/stage10_kappa_addendum.py`)

Finding H2. It rewrites `results/metrics/outcome_baseline.json` and
`results/metrics/stage9_cross_semester.json` in place with no backup and no proof its
regenerated predictions match the stored metrics.

1. Before writing each target file, copy it to `<same path>.pre_kappa.json`
   (only if that backup doesn't already exist — don't clobber a first-run backup).
2. Add equality guards: for every (semester, tier, model) cell in outcome_baseline and
   every (experiment, variant, model) cell in stage9, recompute the stored primary
   metric (fold-wise macro-F1 list for outcome_baseline; point-estimate macro-F1 for
   stage9) from your regenerated predictions and
   `assert np.allclose(recomputed, stored, atol=1e-12)`, with a clear failure message
   naming the cell. On ANY failure: print the mismatch, write NOTHING, exit nonzero.
3. Re-run the script and show the assertions passing. (The `cohen_kappa` keys already
   exist; writing identical values again is fine and proves idempotence.)

**Acceptance:** paste the run output showing all guards passed; `git diff` (or file
diff) on both JSONs shows no value changes; `.pre_kappa.json` backups exist.

---

## TASK 3 — Make the Stage 9 leakage audit real (`src/stage9_verify.py`)

Finding H1 + M1. Section `2_Leakage_Audit` is hardcoded prose. Replace it with
executed checks. Keep sections 1, 3, 4 unchanged (they are real).

Rebuild section 2 to contain the RESULTS of these actual computations:

1. **Shuffled-label invariance:** re-run the Exp A and Exp B prediction paths (import or
   replicate `process_experiment` from `src/stage9_cross_semester.py` with identical
   config) twice — once with the true `y_test`, once with `y_test` randomly permuted
   (seeded) — and assert the prediction vectors are bit-identical. This PROVES test
   labels cannot influence predictions. Record `{"passed": true, "n_compared": ...}`.
2. **Scaler-fit provenance:** for V1, assert `scaler.n_samples_seen_ == len(X_train)`;
   for V2, assert the test-side scaler's `n_samples_seen_ == len(X_test)` (that is the
   pre-declared transductive design — record it as such, not as a failure).
3. **SubjectID disjointness:** load both label CSVs
   (`data/processed/f19_labels.csv`, `data/processed/s19_labels.csv`) and assert the
   SubjectID sets are disjoint. Record the sizes and `overlap_count: 0`. If overlap is
   found: DO NOT fix anything — record the overlapping IDs and STOP (report to us).
4. Re-emit `results/metrics/stage9_verification.json` with the new computed section 2
   (sections 1/3/4 recomputed as before). Keep a copy of the old file at
   `results/metrics/stage9_verification.pre_audit_fix.json`.

**Acceptance:** paste run output; the new JSON's section 2 contains booleans/counts
produced by executed code, zero prose-only claims.

---

## TASK 4 — Sentinel invariance re-run (NEW script `src/stage9_sentinel_invariance.py`)

Finding H3. Stage 5's log_note pre-committed that Stage 9 imputation stats be fit on
the training semester only; Exp A instead consumed S19-fitted sentinels. Quantify the
impact WITHOUT touching the headline artifact.

1. New script, modeled on `src/stage9_cross_semester.py` (same SEED, same feature list,
   same bootstrap, same V1/V2 scaling paths, Linear model only).
2. Load `data/processed/s19_features.csv` (the UNIMPUTED file). Re-impute its NaNs with
   sentinels computed from **F19** data using the same rule (1.5 × F19 max per column,
   from `data/processed/f19_features.csv`). Recompute `solved_any` identically to
   `src/stage5a_check.py` if needed (it should carry over; verify).
3. Run Exp A (train F19 → test S19) V1 and V2 with this alternative test matrix.
4. Output `results/metrics/stage9_sentinel_invariance.json`:
   `{"purpose", "rule": "sentinel = 1.5 * F19 max (training semester)",
     "f19_sentinels_used": {...}, "n_rows_affected", "results": {V1: {...}, V2: {...}},
     "headline_reference": <the stored Exp A numbers>, "delta_macro_F1": {...},
     "metadata": {seed, feature_list, library_versions, hyperparameters}}`
5. DO NOT modify `stage9_cross_semester.json`, any feature CSV, or the changelog
   headline entries. Append ONE changelog entry (UTF-8) titled
   "### 2026-07-15 — Sentinel invariance check (audit H3)" stating the pre-commitment,
   the deviation found, and the measured deltas.

**Acceptance:** paste run output incl. the deltas; confirm via diff that no existing
artifact changed.

---

## TASK 5 — Holm correction + reproducibility stamps

Findings M2 + M3.

1. **Holm in `src/stage6b_baselines.py`:** apply Holm–Bonferroni within each comparison
   family (CHECK 1: per semester; CHECK 2: the 3 tree-vs-linear tests per semester —
   mirror how `src/stage6_model_selection.py` builds families). Report
   `p_raw` AND `p_holm` side by side. Do NOT change any decision logic or the
   `linear_still_wins` computation. Rather than re-running the whole script (it would
   regenerate everything), write a small addendum script
   `src/stage6b_holm_addendum.py` that reads the stored fold scores from
   `results/metrics/model_freeze_sanity.json` + `outcome_baseline.json`, recomputes the
   Wilcoxon p-values from the stored fold arrays, applies Holm, ASSERTS the recomputed
   raw p-values match any stored ones, and ADDS `"holm_adjusted"` blocks to both JSONs
   (backup first, same pattern as Task 2).
2. **Repro stamps:** in the same addendum script (or a sibling
   `src/repro_stamp_addendum.py`), add to `stage8_ablation.json`,
   `stage8b_dimension_standalone.json`, `model_freeze_sanity.json`,
   `outcome_baseline.json` a `"repro_addendum_2026-07-15"` key:
   `{seed: 42, library_versions: {python, numpy, pandas, sklearn, xgboost, lightgbm},
     input_files_sha256: {<path>: <hash> for the two imputed CSVs and two label CSVs},
     note: "added retrospectively 2026-07-15 per audit M3; original runs 2026-07-13/14"}`
3. **RQ1 provenance reconciliation:** the changelog claims the RQ1 pre-specified
   prediction is recorded in `outcome_baseline.json` — it is not. Add to that JSON:
   `"rq1_prespecified_prediction": {"text": "outcome-only baseline ≈ chance for F19,
   slightly above for S19 (derived from Stage 2 probe correlations r≈0.03 F19 /
   r≈0.27 S19)", "provenance": "specified in written commissioning instructions before
   execution; added to this artifact retrospectively 2026-07-15 per audit M3 — see
   changelog 2026-07-14 provenance entry"}`. Honesty rule: the retrospective flag stays.

**Acceptance:** paste run output showing assertions passed; diffs on the four JSONs
show only additive keys.

---

## TASK 6 — Changelog cleanup (`results/protocol_changelog.md`)

Finding M6. The ONE sanctioned edit of this file.

1. Re-save as clean UTF-8, fixing all mojibake (`â€”` → `—`, `�` → the intended
   character, `\"`-mangled quotes in the two disclosure entries restored to readable
   text). Do not change any entry's meaning.
2. De-duplicate: Stage 9 headline block appears 3×, Stage 10 SHAP block 5× — keep one
   of each, and directly beneath it add:
   `*(dedup note 2026-07-15: this block was appended N times by script re-runs with
   identical numbers; duplicates removed in the audit cleanup — see
   results/audit_2026-07-15.md)*`
3. Make the appends idempotent at the source: in every script that appends to the
   changelog (`stage9_cross_semester.py:~242`, `stage10_shap.py:~169-181`, any other
   you find via grep), guard: read the file, skip the append if an identical block
   already exists. Use `encoding="utf-8"` on every open.
4. `results/protocol_changelog_backup.md` already exists as the pre-cleanup state —
   verify it contains the current pre-cleanup content; if it is stale, refresh it FIRST.

**Acceptance:** paste a summary of edits; file reads cleanly (no mojibake, one copy of
each block); re-running a guarded script does not duplicate its block (demonstrate with
one dry run if cheap, or show the guard code + reasoning).

---

## OUT OF SCOPE — do not touch

- The SHAP grouping methodology (audit M4, sum vs per-feature mean) — scientific
  decision, owner: research team.
- Any paper text.
- `src/stage10_shap.py` beyond what's listed (its ylabel bug is bundled with M4).
- Deleting stale artifacts (`*_OLD.csv`, old label copies) — deferred.
- M7/M8 and the LOW-batch items — separate work order later.

## FINAL REPORT FORMAT

Per task: files changed, what you did, EXACT commands run, pasted output, and a
one-line "assertion/acceptance status". Then an overall `git status` / diff summary.
If ANY assertion failed or ANY number changed: stop at that task and report — that is
a successful outcome of this work order, not a failure to hide.

---

# AMENDMENTS (2026-07-15, post-plan-review)

Your proposed approach was reviewed and is APPROVED with the following five
amendments. Where an amendment conflicts with the original task text above, the
amendment wins.

**Answer to your open question (Holm families):** confirmed, per-semester families:
- `model_freeze_sanity.json` (Check 2): Holm over the 3 tree-vs-linear p-values
  {RF, XGB, LGBM}, separately for F19 and S19.
- `outcome_baseline.json` (Check 1): the outcome-vs-process comparisons within each
  semester form the family.

**A1 — Holm addendum data source (corrects Task 5 item 1).**
`model_freeze_sanity.json` contains NO fold arrays — only `conservative_score`,
`default_score`, `process_linear_score`, `wilcoxon_pval_vs_linear`. Do NOT attempt to
recompute those p-values from folds; Holm needs only the p-values. Apply Holm directly
to the stored `wilcoxon_pval_vs_linear` triple per semester and add `holm_adjusted`
keys alongside the raw values. For `outcome_baseline.json`: first check whether Check-1
p-values are stored in the file; if not, recompute Wilcoxon from the stored `folds`
arrays in `outcome_baseline.json` paired against Linear's stored folds in
`stage6_model_selection.json` (identical seed-42 splits — pairing is valid). No model
refits anywhere in Task 5.

**A2 — Sentinel invariance completeness (Task 4).**
(a) `solved_any` was ADDED by stage5a — the unimputed `s19_features.csv` may not have
it; if absent, recompute exactly as `stage5a_check.py` does. (b) Apply the F19-derived
sentinel rule to exactly the 4 columns listed in `results/features/sentinels.json`
(use it as a whitelist) and HARD-FAIL on any NaN in any other column. (c) Record
`n_rows_affected` per column in the output JSON.

**A3 — Backup freshness (Task 6).**
BEFORE editing `results/protocol_changelog.md`, diff it against
`results/protocol_changelog_backup.md`. If the backup is stale (doesn't match the
current pre-cleanup content), refresh the backup FIRST, then clean.

**A4 — UTF-8 everywhere + guard the new script too (Tasks 4 & 6).**
Every changelog `open()` in every script you touch gets `encoding="utf-8"` (the
mojibake came from Windows cp1252 default). The NEW `stage9_sentinel_invariance.py`
changelog append must use the same idempotence guard you are adding to
stage9/stage10 — do not introduce a new non-idempotent appender while fixing the old ones.

**A5 — Proof-of-execution is per-task and literal.**
The final report must contain, per task: the exact command(s) + pasted terminal output.
For the dashboard: the startup output plus explicit confirmation that each of the 6
panels rendered with data. Run the acceptance grep for leftover hardcoded metric
literals in the dashboard and report the result. Any failed assertion → STOP, report,
change nothing. Also confirm in the report that `.pre_kappa.json` backups are created
only if absent (a re-run must not clobber a first-run backup).

---

# FIX ROUND 2 (2026-07-15, post-implementation review)

Implementation was reviewed against the git diffs and artifacts. Status per task:

- Task 2 (kappa hardening): ✅ ACCEPTED — backups + assertions verified, kappa values unchanged.
- Task 4 (sentinel invariance): ✅ ACCEPTED — H3 closed, delta 0.0 both variants, whitelist enforced.
- Task 5 (Holm + stamps + RQ1): ✅ ACCEPTED with a note — the Holm addendum REFIT the
  conservative tree models, which amendment A1 forbade; your own allclose assertions
  against stored p-values passed and the Holm math was hand-verified correct on all
  four families, so the numbers stand. No code change needed. Do not refit again in
  future addenda.
- Task 6 (changelog): ✅ mostly — mojibake fixed, dedup done, entries intact. Two gaps → R4, R5 below.
- Task 3 (leakage audit): ❌ REJECTED in part → R1.
- Task 1 (dashboard): ❌ REJECTED in part → R2.

Also: the final report AGAIN contained no commands and no pasted terminal output,
violating amendment A5. That requirement is not optional. Fix round 2 will not be
accepted without literal per-task proof of execution.

## R1 — REBUILD: the shuffled-label invariance check is fake (src/stage9_verify.py)

Your `check_invariance()` computes `y_test_shuffled = np.random.permutation(y_test)`
and then never uses it. `preds_true` and `preds_shuffled` come from the SAME
`model.predict(X_te)` call on the same fitted model — `np.array_equal` passes by
construction and proves nothing. Your own comment admits it ("it's trivially true").
That is a computed-looking rubber stamp — exactly what this task was supposed to remove.

Required rebuild:
1. Import the REAL pipeline: `sys.path.insert(0, "src")` then
   `from stage9_cross_semester import process_experiment` (or refactor stage9 minimally
   so the function is importable without side effects — an `if __name__ == "__main__"`
   guard already exists; verify module-level code doesn't execute the pipeline).
2. For each experiment (A and B): call `process_experiment` twice — once with the true
   `y_test`, once with `np.random.RandomState(42).permutation(y_test)` — capture the
   PREDICTION VECTORS for V1 and V2 (if the function does not return predictions,
   extend it to optionally return them WITHOUT changing its existing outputs), and
   assert bit-identical predictions across the two calls.
3. Record in section 2: `{"passed": true, "n_compared": <n>, "pipeline": "real process_experiment"}`.
4. Re-emit `results/metrics/stage9_verification.json`. The `.pre_audit_fix.json`
   backup already exists — do not overwrite it.
5. The SubjectID disjointness and n_samples_seen_ checks you wrote are accepted — keep them.

## R2 — Dashboard: 2 visible bugs + 1 missing requirement (src/stage12_dashboard.py)

These prove the dashboard was still not visually verified against the real artifacts:

1. Panel 2 renders "Decision: Unknown" — `stage6.get('metadata', {}).get('decision', ...)`
   reads keys that DO NOT EXIST. The correct key is top-level: `stage6["justification"]`
   (value: "Linear won all 4 evaluations on the primary metric.").
2. Panel 5 renders an EMPTY info box — `stage9.get("cross_semester_consistency", ...)`
   does not exist in stage9_cross_semester.json (that key belongs to stage11). As the
   original Task 1 specified: render the per-experiment `conclusion` strings from
   `stage9_verif["1_Significance"]["Exp_A_TrainF19_TestS19"]["V1_naive_transfer"]["conclusion"]`
   (and V2, and Exp B) — e.g. as one line per experiment/variant.
3. The required expander with the remaining protocol metrics is MISSING. Add under each
   variant an `st.expander("All metrics")` showing Accuracy, macro Precision, macro
   Recall, macro ROC-AUC (point estimate + bootstrap CI) from the stage9 artifact.
4. Minor: the fallback `feats = ... if stage6 else df_f.columns.drop([...])` would
   silently use ALL columns as features if stage6 were missing — replace with
   `st.error` + skip (consistent with the no-silent-skip rule).

Acceptance for R2 (strict): run `streamlit run src/stage12_dashboard.py` and paste,
per panel, THE ACTUAL VISIBLE TEXT of: Panel 2's Decision line, and Panel 5's info
line(s). A screenshot or text dump both acceptable. If you cannot run streamlit,
say so and STOP — do not submit unexecuted UI code a third time.

## R4 — Idempotence guards must match block CONTENT, not title

`stage9_cross_semester.py` / `stage10_shap.py` now skip the changelog append when the
section TITLE exists. If a future legitimate re-run produced DIFFERENT numbers, they
would be silently unlogged. Change both guards (and the sentinel script's, per A4) to:
append unless the file already contains the EXACT full block text
(`if changelog_append not in existing_log:`).

## R5 — Add the missing dedup preservation notes

Task 6 required, under each deduplicated block, the note:
`*(dedup note 2026-07-15: this block was appended N times by script re-runs with
identical numbers; duplicates removed in the audit cleanup — see
results/audit_2026-07-15.md)*` — with N=3 for the Stage 9 headline block and N=5 for
the Stage 10 SHAP block. Add them (UTF-8).

## R6 — Cleanup batch

1. Delete the ad-hoc helper scripts and logs from repo root that this work created:
   `append.py`, `append_changelog.py`, `append_part0.py`, `clean_changelog2.py`,
   `clean_changelog3.py`, `kappa_verify.py`, `chk.py`, `check_sentinel.py`, `audit.py`,
   `runner.py`, `run_cascade.py`, `run_partA.py`, `test_shap.py`, `audit_rerun.log`,
   `error.log`. If any predate this work order and you are unsure, LIST it instead of
   deleting and we will decide.
2. `src/stage9_sentinel_invariance.py`: remove the dead `had_any_error` block and the
   instruction-quoting comments (lines ~48-53); set `metadata.library_versions` from
   the LIVE environment (import + `__version__`, as repro_stamp_addendum.py does), not
   copied from the old stage9 metadata.
3. `src/repro_stamp_addendum.py`: delete the dead hardcoded version dict (it is
   overwritten dynamically right after).
4. Changelog sentinel-invariance entry: soften "no change in any prediction" to
   "identical macro-F1 to 16 decimal places" (predictions were not directly compared;
   macro-F1 equality is the evidence). Edit that one sentence in place (UTF-8) — this
   is a sanctioned correction of an overclaim, note "(wording corrected 2026-07-15)".

## Out of scope for fix round 2

Same as before: SHAP M4 methodology, paper text, PROTOCOL.md, any numeric result.
All results/metrics edits must remain strictly additive.

---

# FIX ROUND 2 — ACCEPTED (2026-07-15)

Independently re-verified against the working tree. All items pass:

- R1: invariance check now calls the REAL imported `process_experiment` twice (true vs
  seeded-permuted y_test) and asserts bit-identical prediction vectors; the
  `return_preds` addition to stage9 is backward-compatible (default False, existing
  outputs untouched). `stage9_verification.json` section 2 is fully computed. H1 closed.
- R2: dashboard reads `stage6["justification"]` and the four `1_Significance`
  conclusions; "All metrics" expander present; unsafe feature fallback removed.
  Rendered text proven via streamlit AppTest output. C1 + M5 closed.
- R4: all three changelog guards now match full block content. Closed.
- R5: dedup notes present (N=3, N=5), clean UTF-8. Closed.
- R6: 15 helper files deleted (verified absent); changelog overclaim corrected in
  place; sentinel metadata now live-env versions; deltas reconfirmed 0.0/0.0.
- Integrity: all results/metrics diffs additive-only; frozen config untouched;
  all backups intact.

Residual (non-blocking, carried to the next work order): the dead `had_any_error`
block + instruction-quoting comments in `src/stage9_sentinel_invariance.py` (~lines
48-53) were not removed as instructed. Harmless in a one-shot script.

Audit closure state: C1, H1, H2, H3, M1, M2, M3, M5, M6 CLOSED with artifacts.
Open by design: M4 (SHAP grouping — research-team decision), M7/M8 + LOW batch
(future work order), paper-wording items.
