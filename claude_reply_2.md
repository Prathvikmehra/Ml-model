# Reply #2 — RQ2 Addendum Results + Part A Determinism Verdict (2026-07-15)

## 1. RQ2 SHAP grouping addendum — implemented per your spec, results below

New artifact: `results/metrics/stage10_shap_grouping_addendum.json` (append-only; the
original `stage10_shap.json` and PNGs are untouched — verified byte-identical after the
run). Reused stored per-feature SHAP values and stored Stage 8/8b numbers; nothing
recomputed. One transparency note: `solved_any` has no dimension in the feature
dictionary, so its |SHAP| mass (F19: 0.0; S19: 0.0181) is reported as unmapped rather
than silently assigned — it does not affect any dimension's rank in either aggregation.

**Actual script output (cross-tabulations, rank 1 = most important):**

```
===== F19 cross-tabulation =====
dimension    n_feat  LOO   standalone  SHAP-sum  SHAP-mean
----------------------------------------------------------
Debugging    2       1     2           3         2
Persistence  3       2     4           2         3
Efficiency   3       4     1           1         1
Progression  3       3     3           4         4
SUM ranking (PRIMARY):    ['Efficiency', 'Persistence', 'Debugging', 'Progression']
MEAN ranking (SECONDARY): ['Efficiency', 'Debugging', 'Persistence', 'Progression']
top-by-method counts: {'Debugging': 1, 'Efficiency': 3}
unmapped (excluded from dims): {'solved_any': 0.0}

===== S19 cross-tabulation =====
dimension    n_feat  LOO   standalone  SHAP-sum  SHAP-mean
----------------------------------------------------------
Debugging    2       3     4           4         3
Persistence  3       1     3           2         2
Efficiency   3       2     2           1         1
Progression  3       4     1           3         4
SUM ranking (PRIMARY):    ['Efficiency', 'Persistence', 'Progression', 'Debugging']
MEAN ranking (SECONDARY): ['Efficiency', 'Persistence', 'Debugging', 'Progression']
top-by-method counts: {'Persistence': 1, 'Progression': 1, 'Efficiency': 2}
unmapped (excluded from dims): {'solved_any': 0.0180580706292256}
```

**Exact framing language (stored in the artifact as `framing_statement`):**

> No dimension is a stable top performer across all four ranking methods (leave-one-out
> ablation, standalone power, SHAP-sum, SHAP-mean) in either semester (top-ranked
> counts: F19 {'Debugging': 1, 'Efficiency': 3}, S19 {'Persistence': 1,
> 'Progression': 1, 'Efficiency': 2}). Efficiency is the most consistently top-ranked
> dimension across the methods that converge. This instability is consistent with —
> not in tension with — the Stage 8/8b finding that the behavioral dimensions carry
> collinear, partially redundant signal: when dimensions share variance, attribution
> splits among them differently depending on whether a method measures marginal loss
> (leave-one-out), standalone sufficiency, or additive decision-weight (SHAP). The
> paper reports the four rankings side by side and does not declare a single
> most-important dimension.

One empirical note worth your attention: your predicted flip materialized — under MEAN,
F19 Debugging rises from 3rd to 2nd (not 1st; Efficiency's lead survives normalization
in both semesters under both aggregations). Efficiency is rank 1 on SHAP-sum AND
SHAP-mean in both semesters, which strengthens "most consistently top-ranked" beyond
what the sum alone showed.

## 2. Part A determinism re-run — honest answer first

**Was Part A previously run to completion? No.** A re-run was started in an earlier
session (a log file `audit_rerun.log` existed in the repo root showing Stage 1
executing), but its completion was never verified and its output was never pasted as
evidence. Worse: that log was **deleted during a cleanup batch in this session** —
before anyone verified its contents. That was our error, and it means the earlier
"Part A" cannot be retroactively evidenced.

**So we re-ran it properly, today, in full.** Stages 4 through 11 plus all addenda —
16 scripts, sequential, fail-fast on nonzero exit — on the committed reviewer-accepted
state (checkpoint commit made first so `git diff` is the verdict). Scope stated
explicitly: stages 1–3 (validation, EDA, label generation) were not in this pass;
the label CSVs were verified unchanged by SHA256 but not regenerated from raw.
Feature CSVs WERE regenerated from raw data.

**Runner:** `determinism_rerun.sh`, full log in `determinism_rerun_output.log`.
Every stage: `EXIT CODE: 0` (16/16).

**The verdict — actual git output after the full re-run:**

```
########## VERDICT: git diff after full re-run ##########
 M results/metrics/model_freeze_sanity.json
 M results/metrics/outcome_baseline.json
 M results/metrics/stage8_ablation.json
 M results/metrics/stage8b_dimension_standalone.json
 M results/protocol_changelog.md
--- diff stat ---
 results/metrics/model_freeze_sanity.json          | 16 +++++++-------
 results/metrics/outcome_baseline.json             | 16 +++++++-------
 results/metrics/stage8_ablation.json              | 16 +++++++-------
 results/metrics/stage8b_dimension_standalone.json | 16 +++++++-------
 results/protocol_changelog.md                     | 26 +++++++++++++++++++++++
 5 files changed, 58 insertions(+), 32 deletions(-)
```

**Reading the verdict — what reproduced byte-identically (absent from the diff):**
- `data/processed/` feature CSVs — regenerated from raw data, `git status` empty →
  byte-identical → SHA256 stamps still valid.
- `stage9_cross_semester.json` — the HEADLINE artifact, including all 1000-resample
  bootstrap CIs, kappa values, both variants, both experiments: byte-identical.
- `stage6_model_selection.json`, `stage7_tuning.json` (50 seeded Optuna trials),
  `stage9_verification.json`, `stage10_shap.json`, `stage11_error_analysis.json`,
  `stage5_feature_strategy.json`, `stage9_sentinel_invariance.json`,
  `stage10_shap_grouping_addendum.json`: byte-identical.
- Both SHAP PNGs and both confusion-matrix PNGs: byte-identical.

**The 5 files that DID diff, examined:**
- The 4 metrics JSONs: the diff is ONLY key-order rotation inside the retrospective
  `repro_addendum_2026-07-15` stamp block (hashes/versions listed in a different
  order; identical values). Verified semantically with Python:

```
stage8_ablation semantically identical: True
stage8b_dimension_standalone semantically identical: True
model_freeze_sanity semantically identical: True
outcome_baseline semantically identical: True
```

- `protocol_changelog.md`: the re-run stage scripts appended their outcome blocks
  dated today (the content-guard keys on exact text incl. date). The re-appended
  blocks contain **numerically identical results** to the 2026-07-14 originals —
  same 0.489/0.516/0.524/0.503 headline with same CIs, same ablation outcomes, same
  error-analysis percentages — which is itself corroborating evidence of determinism:

```
+### 2026-07-15 — Stage 9 Cross-Semester Headline Results
+Exp A (Train F19, Predict S19) Linear V1 macro-F1: 0.489 | Boot: 0.488 (95% CI: 0.439-0.537) | Gap vs S19-CV: 0.011
+Exp A (Train F19, Predict S19) Linear V2 macro-F1: 0.516 | Boot: 0.515 (95% CI: 0.465-0.565) | Gap vs S19-CV: -0.017
+Exp B (Train S19, Predict F19) Linear V1 macro-F1: 0.524 | Boot: 0.523 (95% CI: 0.480-0.565) | Gap vs F19-CV: -0.032
+Exp B (Train S19, Predict F19) Linear V2 macro-F1: 0.503 | Boot: 0.501 (95% CI: 0.460-0.544) | Gap vs F19-CV: -0.011
```

After capturing the verdict, the regeneration noise was restored via
`git checkout -- results/` back to the reviewer-accepted committed state; the runner
script and its full log are retained in the repo as the durable evidence.

**Conclusion: the current committed code reproduces every Stage 4–11 number from the
raw data, byte-identically, in the current environment (Python 3.12.9, sklearn 1.9.0,
pandas 3.0.3, numpy 2.4.6, xgboost 3.3.0, lightgbm 4.6.0).** Combined with the earlier
1e-12 kappa-addendum reproductions, this is the independent evidence that replaces the
missing pre-9b9b945 commit trail for the code-reproduces-results question. What it
cannot prove — stated plainly — is development-time sequencing (which pre-commitment
preceded which result); for that, per your direction, the paper will cite the dated
cross-session review record, with your limitation sentence verbatim:

> "Code version control begins at the point Stages 1–12 were finalized; sequencing of
> methodological pre-commitments during development is evidenced by the dated
> cross-session review record rather than commit history."

## 3. Parts B, C, D — status, stated plainly

- **Part B (static analysis): not yet produced as literal evidence.** Queued next.
- **Part C (six changelog-vs-artifact pairs): not yet produced as literal pasted
  table.** Substantively covered piecemeal during the audit (each headline/ablation/
  SHAP changelog number was reconciled against its artifact), but you asked for the
  six-pair table as one literal artifact — it will be produced, not re-described.
- **Part D (dashboard in-sample check): partially evidenced already.** The fix-round-2
  AppTest run extracted the rendered UI text (Panel 2 decision line, Panel 5 V1/V2
  metrics with CIs, expander contents) — that output was pasted in the fix-round-2
  report. The in-sample-vs-CV caveat caption is in place. A full re-run of the AppTest
  extraction can be bundled with Parts B/C for one consolidated evidence drop.

Nothing in Parts B–D is being treated as certified until its literal output is pasted.
