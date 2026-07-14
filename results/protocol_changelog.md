# Protocol Changelog

* **2026-07-13**: Event tree confirmed: `Run.Program` (root) → `Compile` → `Compile.Error` (100% parent linkage) — basis for "one `Run.Program` = one attempt" in Stage 4.
* **2026-07-13**: X-Grade provenance: RESOLVED — per the dataset curator's ProgSnap2Analysis toolkit (Thomas Price, github.com/thomaswp/ProgSnap2Analysis), X-Grade is a deliberately metric-agnostic per-cohort measure ("any metric of course performance"). F19 (0–100) and S19 (0–1) are each cohort's own grade metric at its own scale, NOT asserted to be the same instrument. Within-semester quantile-based classification is the appropriate handling; to be stated in the paper's Limitations.
* **2026-07-13**: `X_Grade_normalized` added (F19 ÷100; S19 unchanged) as a NEW column, original preserved; purpose: it aligns scales for visual display only and does NOT imply the two grade measures are equivalent. No modeling stage depends on it.
* **2026-07-13**: Scope decision: cross-semester regression is OUT OF SCOPE; Stage 9 is classification-only per the five RQs; regression (Stage 6) stays within-semester on each semester's native X-Grade scale.
* **2026-07-13**: S19 Subject.csv duplicate SubjectID `a64a1476544db9bd76a6d1f024a3a8c6`: fully-identical row, benign, collapsed via full-row dedup; effective N remains 372.
* **2026-07-13**: F19 extra-assignment alignment check performed (reference `results/assignment_alignment_check.json`). Outcome: identical 5 assignments and 50 problems in both semesters. No F19-only assignments found. Diagnostic flag raised for elevated event volume on Assignment 492.0 in F19.
* **2026-07-13**: Assignment 492 diagnostic performed (reference `results/features/assignment_492_diagnostic.json`). Outcome: 97.6% of F19 subjects (494/506) active on 492, indicating broad-based engagement rather than a narrow subset. All 492 ProblemIDs shared with S19.
* **2026-07-13**: Stage 5a NaN Sentinel Imputation values applied to S19 (F19 had 0 NaNs):
  - `debug_mean_recovery_attempts`: 20.08
  - `debug_mean_recovery_seconds`: 117855.04
  - `eff_mean_attempts_to_first_success`: 30.07
  - `eff_compile_errors_per_solved`: 51.0
* **2026-07-13**: Time-feature Stage 9 risk: F19/S19 per-event gap distributions are near-identical (95th-pct 150s vs 132s); the ~4× difference in mean time features is driven by the heavy idle tail (session/day spread), not bulk behavior; mitigation deferred to Stage 9 (within-semester standardization or median/session-capped time features). 
* **2026-07-13**: Stage 5 selected Strategy B (normalized_ratio features). Rationale corrected: Strategy B wins on per-subject signal within semesters (won 3 of 4 evaluations), not just cross-semester scale control.
* **2026-07-13**: Stage 6 Model Selection completed. Frozen architecture for Stages 7-12: Linear (LogisticRegression for clf, LinearRegression for reg).

### 2026-07-14 — Model architecture frozen: Linear (post-Check-2 ruling)
Decision: frozen architecture remains Linear (LogisticRegression / LinearRegression), per Stage 6.

This is a NEW decision, distinct from the Stage 6 tie-break. The original tie-break only governed F19/S19 disagreement under DEFAULT hyperparameters — which never triggered (Linear won 4/4 at defaults). Check 2 (fair-fight, 2026-07-14) re-ran RF/XGB/LGBM with one conservative regularization config each on Strategy B:
  F19: Linear 0.492 > RF 0.472, XGB 0.465, LGBM 0.450.
  S19: conservative RF 0.510 vs Linear 0.499, Wilcoxon p=0.695 (statistical tie).

Ruling — Linear stays frozen despite the non-significant S19 tie, on two grounds:
  1. Stability. Linear is consistent across all four conditions (F19/S19 × default/conservative). Trees are not: RF 0.445→0.510 under regularization, LGBM 0.433→0.420 (worse). "Fair tree default at this N" is underdetermined; a model whose rank depends on an arbitrary regularization pick is a worse basis for a cross-semester headline than one consistently fine everywhere.
  2. Explainability (RQ5). Linear coefficients + SHAP is a cleaner narrative than SHAP on a tree that only tenuously tied on one semester.

Rejected: (a) re-running Stage 6 with a tree regularization search — that is hyperparameter-choice p-hacking. (b) Tuning both Linear and RF in Stage 7 — disproportionate effort for a non-significant, one-semester difference.

Secondary comparison for Stage 9: the conservative-RF config (fixed hyperparameters, in results/metrics/model_freeze_sanity.json) will be RUN through the Stage 9 cross-semester harness (no tuning) and reported as a robustness check alongside the Linear headline. Note: Check 2's numbers are within-semester CV and are NOT directly comparable to Stage 9 cross-semester scores; the fixed config must be re-run cross-semester for a fair comparison.

PRE-COMMITMENT (frozen): this decision is NOT reopened after Stage 9 results are seen. If Linear underperforms cross-semester, that is a result to report and discuss — not a cue to swap in RF. Re-selecting the model on the test outcome it is meant to report cleanly is a protocol violation. Frozen as of 2026-07-14.

### 2026-07-14 — Stage 7 Tuning Outcome
Decision: Tuning showed no supported gain across all configurations (p > 0.05 or baseline won). Baseline retained.

### 2026-07-14 — Stage 8 Ablation Outcomes
Most important dimension (largest mean delta): F19 = Debugging, S19 = Persistence.
There is NO cross-semester agreement on the top dimension.

### 2026-07-14 — Stage 9 framing pre-commitment (before results seen)
Stage 9 will report cross-semester macro-F1 ALONGSIDE each model's within-semester CV macro-F1 as an explicit "generalization gap" — an informative quantity regardless of direction. Pre-committed interpretation: if cross-semester performance is near chance, this is reported and discussed as evidence that process-based competency signal, while demonstrated within-cohort (RQ1), does not transfer directly across cohorts without further adaptation — a negative-transfer result that motivates future cross-cohort feature normalization, NOT a failure of the core method. Additionally, both time-feature variants (raw-absolute vs within-semester-standardized) are pre-declared and both reported; the conservative-RF fixed config is re-run through the cross-semester harness as a robustness comparison. This framing is committed prior to seeing any Stage 9 result, consistent with the RQ1 pre-registration discipline. Frozen 2026-07-14.

### 2026-07-14 — Stage 8b Dimension Standalone Outcomes
Most important STANDALONE dimension: F19 = Efficiency, S19 = Progression.
There is NO cross-semester agreement on the top standalone dimension.
In F19, the standalone ranking DIFFERS from the leave-one-out ranking.
In S19, the standalone ranking DIFFERS from the leave-one-out ranking.

### 2026-07-14 — Stage 9 Cross-Semester Headline Results
Exp A (Train F19, Predict S19) Linear V1 macro-F1: 0.489 | Boot: 0.488 (95% CI: 0.439-0.537) | Gap vs S19-CV: 0.011
Exp A (Train F19, Predict S19) Linear V2 macro-F1: 0.516 | Boot: 0.515 (95% CI: 0.465-0.565) | Gap vs S19-CV: -0.017
Exp B (Train S19, Predict F19) Linear V1 macro-F1: 0.524 | Boot: 0.523 (95% CI: 0.480-0.565) | Gap vs F19-CV: -0.032
Exp B (Train S19, Predict F19) Linear V2 macro-F1: 0.503 | Boot: 0.501 (95% CI: 0.460-0.544) | Gap vs F19-CV: -0.011

### 2026-07-14 — Stage 9 Cross-Semester Headline Results
Exp A (Train F19, Predict S19) Linear V1 macro-F1: 0.489 | Boot: 0.488 (95% CI: 0.439-0.537) | Gap vs S19-CV: 0.011
Exp A (Train F19, Predict S19) Linear V2 macro-F1: 0.516 | Boot: 0.515 (95% CI: 0.465-0.565) | Gap vs S19-CV: -0.017
Exp B (Train S19, Predict F19) Linear V1 macro-F1: 0.524 | Boot: 0.523 (95% CI: 0.480-0.565) | Gap vs F19-CV: -0.032
Exp B (Train S19, Predict F19) Linear V2 macro-F1: 0.503 | Boot: 0.501 (95% CI: 0.460-0.544) | Gap vs F19-CV: -0.011

### 2026-07-14 â€” Stage 9 Cross-Semester Headline Results
Exp A (Train F19, Predict S19) Linear V1 macro-F1: 0.489 | Boot: 0.488 (95% CI: 0.439-0.537) | Gap vs S19-CV: 0.011
Exp A (Train F19, Predict S19) Linear V2 macro-F1: 0.516 | Boot: 0.515 (95% CI: 0.465-0.565) | Gap vs S19-CV: -0.017
Exp B (Train S19, Predict F19) Linear V1 macro-F1: 0.524 | Boot: 0.523 (95% CI: 0.480-0.565) | Gap vs F19-CV: -0.032
Exp B (Train S19, Predict F19) Linear V2 macro-F1: 0.503 | Boot: 0.501 (95% CI: 0.460-0.544) | Gap vs F19-CV: -0.011

### 2026-07-14 — Methods note: uncertainty estimators are complementary, not paired
The within-semester CV fold-std (variability across train/test resamples) and the Stage 9 bootstrap CI (sampling uncertainty of one fixed train-full/test-full run) estimate DIFFERENT quantities. "Cross-semester delta sits inside fold-std" is a suggestive complementary comparison, NOT a formal paired test. To be stated as such in the paper's methods; do not imply the two are directly commensurable. Cohen's kappa (chance-adjusted) added to RQ1/RQ4 comparisons as a chance-robust, reviewer-legible companion to macro-F1.

### 2026-07-14 — Stage 10 SHAP Dimension Rankings
F19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Debugging', 'Progression']. DISAGREES with Stage 8b standalone power ranking.
S19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Progression', 'Debugging']. DISAGREES with Stage 8b standalone power ranking.

### 2026-07-14 — Stage 11 Descriptive Error Analysis
Errors are strongly ordinal: 86.3% of F19 errors and 80.9% of S19 errors are adjacent (Low↔Medium or Medium↔High). Severe Low↔High errors are very rare (13.7% F19, 19.1% S19). Misclassifications systematically concentrate near the X-Grade tertile boundaries and the model heavily leverages the 2nd-best probability choice when wrong.

### 2026-07-14 � Provenance record: RQ1 pre-specified prediction (documentation gap, closed)
The final audit found the RQ1 prediction was never logged in this changelog. Honest record: the prediction (outcome-only baseline � chance for F19, slightly above for S19; derived from Stage 2 probe correlations r�0.03 F19 / r�0.27 S19) was specified in the written commissioning instructions for the outcome-baseline experiment BEFORE execution, and recorded in results/metrics/outcome_baseline.json alongside the results. It was not entered here at the time � a documentation omission, corrected now (2026-07-14, after results are known). The paper will phrase this as " pre-specified in the experiment protocol prior to execution,\ NOT as a timestamped changelog pre-registration.

### 2026-07-14 � Disclosure: V1-as-lead designation formalized post-results
The Stage 9 pre-commitment declared both variants (V1 naive / V2 within-semester standardized) would be reported but did not designate a lead. \V1 is lead\ was formalized AFTER results were seen. Rationale is methodological, not performance-based: V1 uses no target-cohort information (most conservative claim). The designation is against-interest: V2's average macro-F1 (0.5095) marginally exceeds V1's (0.5065). The paper will present both variants with equal prominence and disclose this post-hoc formalization.

### 2026-07-14 — Stage 10 SHAP Dimension Rankings
F19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Debugging', 'Progression']. DISAGREES with Stage 8b standalone power ranking.
S19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Progression', 'Debugging']. DISAGREES with Stage 8b standalone power ranking.

### 2026-07-14 — Stage 10 SHAP Dimension Rankings
F19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Debugging', 'Progression']. DISAGREES with Stage 8b standalone power ranking.
S19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Progression', 'Debugging']. DISAGREES with Stage 8b standalone power ranking.

### 2026-07-14 — Stage 10 SHAP Dimension Rankings
F19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Debugging', 'Progression']. DISAGREES with Stage 8b standalone power ranking.
S19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Progression', 'Debugging']. DISAGREES with Stage 8b standalone power ranking.

### 2026-07-14 — Stage 10 SHAP Dimension Rankings
F19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Debugging', 'Progression']. DISAGREES with Stage 8b standalone power ranking.
S19 SHAP Grouped Ranking: ['Efficiency', 'Persistence', 'Progression', 'Debugging']. DISAGREES with Stage 8b standalone power ranking.

### 2026-07-14 � stage10 SHAP background subsample seeded (rng 42); local explanations now deterministic; grouped rankings unchanged.
