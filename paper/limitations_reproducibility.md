# Paper: Queued Commitments and Verbatim Language

Seed file for the manuscript phase. Every item below was committed to during the
audited pipeline phase (sources: `results/protocol_changelog.md`,
`results/audit_2026-07-15.md`, the outside-review exchange). The pipeline and its
artifacts are closed as of 2026-07-15 — this file is the handoff.

## Reproducibility limitation paragraph (VERBATIM — reviewer-approved final wording)

> Version control begins at pipeline finalization (a single reconstructed commit);
> sequencing of methodological pre-commitments during development is evidenced by a
> dated cross-session review record rather than commit history. One designation —
> presenting V1 as the lead cross-semester metric — was formalized after Stage 9
> results were observed; this is disclosed against interest (V2 scored marginally
> higher) and both variants are reported with equal prominence throughout.

## Other queued commitments (each must appear in the manuscript)

1. **X-Grade provenance (Limitations):** X-Grade is a deliberately metric-agnostic
   per-cohort measure (per the dataset curator's toolkit); F19 (0–100) and S19 (0–1)
   are each cohort's own grade metric at its own scale, not the same instrument.
   Within-semester quantile classification is the appropriate handling; no
   cross-cohort grade equivalence is claimed.

2. **Uncertainty estimators are complementary, not commensurable (Methods):**
   within-semester CV fold-std and the Stage 9 bootstrap CI estimate different
   quantities; "cross-semester delta sits inside fold-std" is a suggestive
   complementary comparison, not a formal paired test.

3. **RQ1 prediction provenance (Methods):** phrase as "pre-specified in the
   experiment protocol prior to execution," NOT as a timestamped changelog
   pre-registration; the artifact record was added retrospectively with an explicit
   flag (see `outcome_baseline.json → rq1_prespecified_prediction`).

4. **V1 sentinel claim, softened (Methods/Limitations):** V1 uses no target-cohort
   information beyond a pre-registered imputation constant affecting 5/372 test rows
   (feature distributions only, never labels); measured impact exactly 0.0 at the
   per-prediction level (`results/metrics/stage9_sentinel_invariance.json`).

5. **Stage 11 labeling (Results):** the error analysis describes within-semester
   10-fold CV predictions of the frozen model, NOT the Stage 9 cross-semester test
   predictions. Do not conflate.

6. **Model selection phrasing (Results):** rank-based ("won all 4 evaluations on the
   primary metric"), never as a statistically supported superiority claim — most
   pairwise Holm-adjusted tests were non-significant.

7. **RQ2 framing (Results/Discussion):** report the four dimension rankings
   (leave-one-out, standalone, SHAP-sum primary, SHAP-mean secondary) side by side
   from `results/metrics/stage10_shap_grouping_addendum.json`; declare NO single
   winning dimension; Efficiency is the most consistently top-ranked (rank 1 on both
   SHAP aggregations in both semesters); frame the cross-method instability as
   consistent with the dimensions' collinearity. Use the addendum's
   `framing_statement` verbatim where possible. Cite the addendum artifact, not the
   original PNGs (known y-axis mislabel, documented in the addendum). One-line future
   work: composite-feature SHAP.

8. **Kappa (Results):** report Cohen's kappa alongside macro-F1 for RQ1/RQ4
   (cross-semester 0.24–0.29, "fair" agreement) as the chance-robust companion metric.

9. **Chance floors (Results):** stratified-random macro-F1 ≈ 0.305 (S19) / 0.312
   (F19), majority-class ≈ 0.17 — from `stage9_verification.json → 4_Chance_Baselines`.

## Headline numbers (for the abstract — from artifacts, never retype from memory)

- Exp A (F19→S19): V1 0.489 (CI 0.439–0.537), V2 0.516 (CI 0.465–0.565)
- Exp B (S19→F19): V1 0.524 (CI 0.480–0.565), V2 0.503 (CI 0.460–0.544)
- All four CIs contain the within-semester CV reference (generalization gap ≈ 0).
- Outcome-only baseline ≈ 0.28 macro-F1 (F19) vs ≈ 0.49 process model.
- Errors 86.3% (F19) / 80.9% (S19) adjacent-class; severe Low↔High rare.
- N = 506 (F19) + 372 (S19); 12 Strategy-B features; LogisticRegression, seed 42.
