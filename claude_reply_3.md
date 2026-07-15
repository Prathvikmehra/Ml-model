# Reply #3 — Final Verification Gate: Stages 1–3 Determinism + Parts B/C/D (2026-07-15)

Both remaining items, as literal pasted evidence. Nothing unexpected surfaced.

---

## Item 1 — Stages 1–3 determinism check

Checkpoint state: committed at `2e0c804` (clean tree confirmed before the run).
Runner: `determinism_stages123.sh`; full log committed as `determinism_stages123_output.log`.

**Actual output (tail; full log in repo):**

```
STAGES 1-3 DETERMINISM CHECK started Wed, Jul 15, 2026  6:33:27 PM

########## RUNNING src/stage1_validate.py --f19 data/raw/F19 --s19 data/raw/S19 ##########
  [S19] subjects in events: 413, in grade table: 372
  [S19] WARNING: 41 subjects have events but no X-Grade (will be unusable for classification/regression labels)

[Cross-semester] Checking ID alignment...
  ProblemID overlap: 50 shared / 50 F19 / 50 S19
  AssignmentID overlap: 5 shared / 5 F19 / 5 S19

STAGE 1 PASSED. Safe to proceed to Stage 2 (EDA).
EXIT CODE: 0

########## RUNNING src/stage2_eda.py --f19 data/raw/F19 --s19 data/raw/S19 ##########
EXIT CODE: 0

########## RUNNING src/stage3_labels.py --f19 data/raw/F19 --s19 data/raw/S19 ##########
EXIT CODE: 0

########## VERDICT: git diff after stages 1-3 re-run ##########
--- diff stat ---

--- label CSVs byte-check (must be EMPTY = identical) ---
--- eda_summary.json byte-check (must be EMPTY = identical) ---
--- label_summary.json byte-check (must be EMPTY = identical) ---

STAGES 1-3 DETERMINISM CHECK finished Wed, Jul 15, 2026  6:33:54 PM
```

**Reading the verdict:** `git status --short` and every `git diff --stat` after the
re-run were EMPTY — every Stage 1–3 output regenerated from raw MainTable.csv /
Subject.csv today is byte-identical to the committed versions: both label CSVs,
`label_summary.json`, `eda_summary.json`, and all 14 EDA PNGs (no PNG drift occurred,
so no separate figure-tolerance argument was needed). Nothing to restore — the re-run
changed zero bytes. The reproducibility chain is now closed end-to-end: raw data →
labels → features → models → headline, all byte-identical under the current
environment. (The 41-subject S19 warning is the known, documented condition — events
without grades — handled by Stage 3's roster logic; N=372 as always.)

---

## Item 2 — Part B: static analysis

Linter: `ruff 0.15.21` (flake8 not installed; ruff present in the venv).

**Statistics (`ruff check src/ --statistics`):**

```
13  F401  [*] unused-import
 6  F841  [ ]  unused-variable
 4  E702  [ ]  multiple-statements-on-one-line-semicolon
 1  E401  [*] multiple-imports-on-one-line
Found 24 errors.
```

All 24 findings are dead-code/style class (unused imports, unused locals, semicolon
joins, one multi-import line). Zero correctness-class findings (no undefined names,
no unreachable code, no comparison bugs). Representative examples from the full output:

```
F401 `warnings` imported but unused        --> src\stage10_kappa_addendum.py:12
F841 Local variable `bars` is assigned to but never used --> src\stage10_shap.py:127
E401 Multiple imports on one line          --> src\repro_stamp_addendum.py:28
```

None are being auto-fixed now — several sit inside frozen stage scripts, and purely
cosmetic edits to frozen files buy nothing at this point. Logged for the hygiene batch.

**Target-leakage greps (literal output):**

```
$ grep -n "X-Grade\|X_Grade\|competency_class" src/stage4_features.py src/stage5_feature_strategy.py src/stage5a_check.py
src/stage5_feature_strategy.py:22:def evaluate_classification(df, features, target_col="competency_class"):
src/stage5_feature_strategy.py:55:def evaluate_regression(df, features, target_col="X-Grade"):

$ grep -n "y_test" src/stage9_cross_semester.py
99:def process_experiment(X_train_raw, y_train, X_test_raw, y_test, return_preds=False):
126:            point_metrics = calc_metrics(y_test, preds, probas)
127:            boot_res, flags = run_bootstrap(y_test, preds, probas)
```

Annotation: `stage4_features.py` and `stage5a_check.py` contain ZERO references to
either target column — feature engineering never touches labels. The two stage5 hits
are the evaluation harness's target parameter (labels used as `y` in CV — that is
what supervised evaluation is). In stage9, `y_test` appears at exactly 3 lines: the
function signature and the two metric calls at lines 126–127, both AFTER `preds` is
produced — consistent with Item 1 of the earlier evidence pass (permuted-label
bit-identity).

---

## Item 2 — Part C: six changelog-vs-artifact pairs

| # | Changelog claim | Artifact evidence | Verdict |
|---|---|---|---|
| 1 | Sentinels (2026-07-13): 20.08 / 117855.04 / 30.07 / 51.0, S19 only | `sentinels.json`: F19 `{}`; S19 `{debug_mean_recovery_attempts: 20.080000000000002, debug_mean_recovery_seconds: 117855.03749999999, eff_mean_attempts_to_first_success: 30.07317073170732, eff_compile_errors_per_solved: 51.0}` | **MATCH** |
| 2 | Stage 5: Strategy B "won 3 of 4 evaluations" | `stage5_feature_strategy.json` rank_table winners: F19-clf **B**, S19-clf A, F19-reg **B**, S19-reg **B** = 3/4; justification: "Disagreement in wins (A:1, B:3). Strategy B selected on average rank (1.25 vs 1.75)." | **MATCH** |
| 3 | Check-2 (2026-07-14): F19 Linear 0.492 > RF 0.472, XGB 0.465, LGBM 0.450; S19 conservative RF 0.510 vs Linear 0.499, p=0.695 | `model_freeze_sanity.json`: F19 linear 0.49160 vs RF 0.47220 / XGB 0.46483 / LGBM 0.44995; S19 RF 0.51050 vs linear 0.49935, `wilcoxon_pval_vs_linear: 0.6953125` (Holm-adjusted 0.6953125, still a tie) | **MATCH** (rounded to 3dp in changelog) |
| 4 | Stage 7 (2026-07-14): "no supported gain across all configurations... Baseline retained" | `stage7_tuning.json` all four tasks: F19-clf p=0.4258, S19-clf p=0.3828, F19-reg p=0.6953, S19-reg p=0.7695 — each with `recommendation: "keep baseline — no supported gain."` | **MATCH** |
| 5 | RQ1 prediction "pre-specified before execution" | The changelog's own 2026-07-14 provenance entry self-discloses: the prediction was NOT changelog-logged before execution; it lived in the written commissioning instructions, and its artifact record (`rq1_prespecified_prediction` in `outcome_baseline.json`) was added retrospectively on 2026-07-15 with an explicit flag. No artifact can prove the timing; the sequencing evidence is the dated cross-session review record. | **CONSISTENT** (self-disclosed retrospective provenance; timing rests on the conversation record, not artifacts — per the agreed limitation sentence) |
| 6 | Stage 9 framing pre-commitment "committed prior to seeing any Stage 9 result" + V1/V2 designation | Framing entry (2026-07-14) precedes the Stage 9 results entry in the changelog and in the cross-session record; its content (both variants reported, conservative-RF re-run, negative-transfer framing) matches what Stage 9 then did. **V1-as-lead: decided AFTER results were seen** — the changelog's own against-interest disclosure says so explicitly, notes V2's mean macro-F1 (0.5095) actually exceeds V1's (0.5065), and commits to equal-prominence presentation. | **CONSISTENT** (framing: pre-dated within the record; V1-lead: post-hoc BY THE PROJECT'S OWN DISCLOSURE, presented with equal prominence — no contradiction between claim and artifact) |

Direct answer to your embedded question: **"V1 is lead" was formalized after seeing
Stage 9's numbers.** The project has never claimed otherwise — that fact was
volunteered in the 2026-07-14 disclosure entry, the designation is against-interest
(V2 scored higher), and the paper will present both variants with equal prominence
and disclose the post-hoc formalization.

---

## Item 2 — Part D: dashboard AppTest re-run (rendered output)

`AppTest.from_file('src/stage12_dashboard.py')` — **0 exceptions**, all 6 panels render:

```
=== HEADERS ===
- 1. Dataset Statistics
- 2. Model Comparison (Within-Semester CV)
- 3. Per-Student Lookup & 4. SHAP Explanations
- 5. Cross-Semester Results
- 6. Error Analysis (Descriptive)

=== INFO BOXES ===
- Decision: Linear won all 4 evaluations on the primary metric.
- **Exp A (F19->S19)** V1: statistically indistinguishable from within-semester | V2: statistically indistinguishable from within-semester
- **Exp B (S19->F19)** V1: statistically indistinguishable from within-semester | V2: statistically indistinguishable from within-semester

=== MARKDOWN (metric blocks) ===
- ### Exp A (Train F19 -> Predict S19)
- **macro-F1:** 0.489 (95% CI: 0.439 - 0.537)  |  **Cohen's Kappa:** 0.258  |  **Chance Floor:** ~0.305
- **macro-F1:** 0.516 (95% CI: 0.465 - 0.565)  |  **Cohen's Kappa:** 0.282  |  **Chance Floor:** ~0.305
- ### Exp B (Train S19 -> Predict F19)
- **macro-F1:** 0.524 (95% CI: 0.480 - 0.565)  |  **Cohen's Kappa:** 0.295  |  **Chance Floor:** ~0.312
- **macro-F1:** 0.503 (95% CI: 0.460 - 0.544)  |  **Cohen's Kappa:** 0.259  |  **Chance Floor:** ~0.312
- (expanders: Accuracy 0.505/0.522/0.530/0.506 with CIs, macro-P/R, ROC-AUC per variant)
```

**The in-sample caveat caption — proven in RENDERED output, not just source.** The
caption only renders when the selected student has a pre-computed Stage 10 SHAP entry,
so the test selected such a student programmatically and re-ran:

```
Selecting student with pre-computed SHAP: 31b69aaab...
in-sample caveat caption rendered: True
RENDERED TEXT: Source: `results/metrics/stage10_shap.json` (Pre-computed misclassified
examples. Note: this is an IN-SAMPLE explanation generated by a model trained and
tested on the same full cohort.)
```

All rendered metric values match `stage9_cross_semester.json` exactly; both V1 and V2
appear with equal prominence in both experiments.

---

## Closing statement

Per your framing: this closes the audit. The evidence chain now runs end-to-end —
raw data → validation → labels → features → model selection → tuning → ablations →
cross-semester headline → SHAP → error analysis → dashboard — with every metric-bearing
artifact byte-identically reproduced from raw data in the current environment, an
executable leakage audit, a quantified-to-zero pre-commitment deviation, static
analysis showing only dead-code-class findings, the six provenance pairs reconciled
(including the two honest retrospective-timing answers), and the dashboard rendering
live artifact values with the in-sample caveat visible. The ML side is done; every
hour from here goes into writing.
