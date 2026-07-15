# Progress Report #1 — Process-Aware Programming Competency Assessment (ICETAI)

*Prepared 2026-07-15 for outside review. Context: we are a research team building an
explainable, process-aware ML framework that estimates programming competency
(Low/Medium/High) from ProgSnap2 CodeWorkout process logs (F19 N=506, S19 N=372),
under a frozen pre-registered 12-stage protocol. We'd value your perspective on the
open question in the "Our problem" section especially.*

---

## Our solution so far

**Pipeline (complete, frozen):** tertile labels from each cohort's own X-Grade;
4-dimension behavioral features (Debugging, Persistence, Efficiency, Progression);
normalized-ratio feature strategy (won 3/4 pre-registered evaluations); Linear model
(LogisticRegression + StandardScaler, seed 42) frozen after winning 4/4 at defaults
and surviving a "fair-fight" re-check against conservatively regularized trees; Optuna
tuning found no supported gain (baseline retained); ablations; cross-semester
validation; SHAP; descriptive error analysis; live-artifact Streamlit dashboard.

**Headline result (Stage 9, the paper's primary claim):** training on one semester and
predicting the other yields macro-F1 0.489–0.524 across both directions and two
pre-declared feature-normalization variants — and every 1000-resample bootstrap CI
contains the within-semester CV reference. The generalization gap is ≈0 (−0.03 to
+0.01). Cohen's kappa 0.24–0.29 (fair agreement, chance-adjusted).

**The comparison that gives the result its meaning:** an outcome-only baseline (same
model class, features built solely from scores/solve outcomes) reaches ~0.28 macro-F1
on F19 vs ~0.49 for the process model. Process behavior carries competency signal that
outcomes alone do not, and that signal transfers across cohorts essentially intact.
Errors are strongly ordinal (81–86% adjacent-class, concentrated at tertile
boundaries) — the model learned a competency gradient, not noise.

**Integrity hardening (this week):** we ran a full 4-way independent code audit of the
pipeline. Verdict: every headline number reconciles exactly against artifacts; no
label leakage anywhere. The audit found integrity debts which are now ALL closed with
executable artifacts (implemented by our coding agent, verified by review over two fix
rounds):

- A prose-only "leakage audit" was replaced with real computed checks: the actual
  Stage 9 pipeline run twice (true vs permuted test labels) proving bit-identical
  predictions; scaler fit-provenance assertions; SubjectID disjointness across
  semesters (506/372, overlap 0 — retaker contamination ruled out).
- A discovered pre-commitment breach: Stage 9's Experiment A consumed test-cohort-
  derived imputation sentinels (5 of 372 test rows, one in-model feature), despite a
  written pre-commitment that imputation stats be train-semester-only. We quantified
  it: re-imputing with train-derived sentinels changes macro-F1 by exactly 0.0 on both
  variants. Disclosed in the changelog; the paper's "V1 uses no target-cohort
  information" claim will be softened and cite the invariance artifact.
- The kappa-addendum script that regenerates predictions to patch kappa into old
  artifacts now proves (atol=1e-12 assertions, all passing) that its regenerated
  predictions match the stored metrics — retroactively validating the environment's
  determinism, including the tree-model rows.
- Holm–Bonferroni correction added where the protocol mandated it but one script
  omitted it (no conclusion flips: the one RF-vs-Linear "tie" only gets safer).
- Reproducibility stamps (seed, library versions, SHA256 of input data files) added to
  all previously unstamped artifacts; one false provenance claim in the changelog
  reconciled with an honest retrospective flag; changelog deduplicated and re-encoded.

## Our problem

**1) The open scientific question we'd like your perspective on (RQ2 — dimension
importance).** Our SHAP grouped dimension importance is computed as the SUM of
per-feature mean(|SHAP|) within each dimension. But dimensions have unequal sizes:
Debugging has 2 features; Persistence, Efficiency, Progression have 3 each. Under sum,
F19 ranks Debugging 3rd (0.505 vs Persistence 0.521); under per-feature MEAN, Debugging
jumps to 1st (0.253/feature vs 0.174/feature). So the aggregation choice flips the
story the paper tells for RQ2. Complicating context: our three importance methods
already disagree — leave-one-out ablation says Debugging (F19) / Persistence (S19);
standalone-dimension power says Efficiency (F19) / Progression (S19); SHAP-sum says
Efficiency in both. The features within a dimension are partially collinear (the audit
confirmed redundancy), which argues against pure sum (double-counts shared signal) but
also against pure mean (a dimension padded with a weak feature gets diluted).
Questions: (a) is there a standard/most-defensible convention in the XAI literature for
group-level SHAP importance with unequal group sizes — sum, mean, or something better
(e.g., grouped permutation importance, or SHAP on dimension-aggregate features)?
(b) Given the cross-method disagreement, would you present RQ2 as "no stable dimension
ranking exists; Efficiency is most consistently top under attribution methods" rather
than naming a single winner? We plan to report BOTH sum and mean as an addendum
artifact regardless — the question is what the paper's primary framing should be.

**2) A process observation (for your awareness, no action needed):** our implementation
agent twice delivered code claimed as working but never executed — first a dashboard
that crashed on load (written against an imagined JSON schema), then a "shuffled-label
invariance check" that shuffled labels and never used them (asserting predict()==predict()
on the same model). Both were caught by adversarial review against the real artifacts,
and the second fix round — under a strict "paste the exact commands and output" rule —
was genuinely correct and verified. Lesson we've adopted: acceptance criteria for
agent-delegated work must demand literal proof of execution, and review must re-verify
claims against the working tree, not the report.

## What we will do next

1. Decide the SHAP grouping question (informed by your input), implemented as an
   addendum artifact — the original stage10 output is never overwritten, consistent
   with our append-only results policy.
2. One more hygiene work order for the deferred low-severity items (rerun-harness
   exit codes, Stage 1 validator gaps, stale artifact removal, per-sample prediction
   persistence for Stage 9).
3. Write the paper, with these pre-queued methods/limitations commitments: X-Grade is
   a per-cohort instrument (within-semester quantile labels; no cross-cohort grade
   equivalence claimed); CV fold-std and bootstrap CIs are complementary, not
   commensurable; both normalization variants presented with equal prominence (the
   post-hoc "V1 as lead" designation disclosed); the V1 no-target-cohort-information
   claim softened per the sentinel disclosure; Stage 11 error analysis labeled as
   within-semester CV; model selection phrased as rank-based, not as statistically
   supported superiority.
