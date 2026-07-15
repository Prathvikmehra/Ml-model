# Final Findings Report — ML Phase Closed (2026-07-15)

*The closing-paperwork confirmation plus the consolidated findings of the entire
audited pipeline, in one document. This is the last exchange before manuscript work.*

---

## Part 1 — The three closing items, confirmed with evidence

### 1. Final changelog entry — written

`results/protocol_changelog.md` now ends with the closure entry. Its actual closing
lines (pasted from the file):

> **Additional verification on record:** executable leakage audit (permuted-test-label
> predictions bit-identical across V1/V2 × both experiments; SubjectID disjointness
> 506/372/0); sentinel-deviation impact quantified as exactly 0.0 (per-prediction
> identity, `stage9_sentinel_invariance.json`); static analysis (ruff 0.15.21) 24
> findings, all dead-code/style class, zero correctness findings; dashboard renders
> all six panels from live artifacts with 0 exceptions and the in-sample SHAP caveat
> visible in rendered output.
>
> **Reproducibility chain closed end-to-end from raw data, 2026-07-15. No further
> modifications to pipeline code or results artifacts; subsequent work is
> manuscript-only.**

The entry also contains both determinism verdicts (with pointers to the two committed
evidence logs), the six-pair provenance table, and the environment stamp.

### 2. Limitation paragraph — recorded verbatim

Your final wording is stored character-for-character in
`paper/limitations_reproducibility.md`, which we expanded into the full manuscript
handoff file: the paragraph, all nine queued paper commitments (X-Grade provenance,
non-commensurable uncertainty note, RQ1 provenance phrasing, softened V1 sentinel
claim, Stage 11 within-semester labeling, rank-based selection phrasing, RQ2
four-rankings framing, kappa companion metric, chance floors), and the headline
numbers block for the abstract — sourced from artifacts, not memory.

### 3. Ruff cleanup — done at the five-minute price point

Scoped strictly to the six non-frozen files (addenda, evidence pass, dashboard):

```
Found 3 errors (3 fixed, 0 remaining).
=== residual across all src ===
11  F401  unused-import
 6  F841  unused-variable
 4  E702  multiple-statements-on-one-line-semicolon
Found 21 errors.
```

The 21 residual findings all live in frozen stage scripts — untouched by design.
Regression guards re-run after the fix, all passing:

```
np.array_equal(all 372 predictions): True   (x2, Exp A V1/V2)
np.array_equal(all 506 predictions): True   (x2, Exp B V1/V2)
ITEM 5 RESULT: all live hashes match stored manifest: True
AppTest: exceptions: 0
sentinel invariance deltas: {"V1": 0.0, "V2": 0.0}
```

Everything committed; tree clean. Full commit chain:
`9b9b945` (pipeline) → `4bfdf71` (SHAP seed) → `698cf28` (audit cycle) →
`bd6980d` (RQ2 addendum) → `2e0c804` (Part A) → `2e0b0f6` (final gate) →
`2597aae` (closing paperwork).

---

## Part 2 — Consolidated findings of the certified pipeline

### The scientific findings

**RQ1 — Can process behavior estimate competency? Yes, and the signal is not the
grades leaking back.** Process model ≈ 0.49 macro-F1 within-semester vs outcome-only
baseline ≈ 0.28 (F19) — a ~20-point gap attributable to *how* students work rather
than *how they scored*. Prediction pre-specified before execution (provenance
self-disclosed as commissioning-instructions-based, artifact-recorded retrospectively
with a flag).

**RQ2 — Which dimensions matter? No stable single winner, and we say so.** Four
ranking methods (leave-one-out, standalone power, SHAP-sum, SHAP-mean) produce three
different winners in F19 alone. Efficiency is the most consistently top-ranked (rank 1
on both SHAP aggregations in both semesters). The instability is consistent with the
measured collinearity across dimensions. Artifact:
`stage10_shap_grouping_addendum.json` (sum primary per SHAP additivity, mean
secondary, your ruling).

**RQ3 — Which model? Linear (LogisticRegression), frozen before the headline was
seen.** Won 4/4 evaluations at defaults; survived a fair-fight against conservatively
regularized trees (one non-significant S19 tie, p=0.695, Holm-adjusted unchanged);
kept on stability and explainability grounds with a written pre-commitment not to
reopen — which held.

**RQ4 — Does it transfer across cohorts? Yes, essentially without loss — the
headline.** Cross-semester macro-F1 0.489–0.524 across both directions and both
pre-declared normalization variants; all four bootstrap CIs contain the
within-semester CV reference; generalization gap −0.03 to +0.01. Kappa 0.24–0.29.
Conservative-RF robustness check run through the identical harness, agrees.

**RQ5 — Explainable? Yes, with honest caveats.** Linear coefficients + seeded
LinearExplainer SHAP; grouped importance reported under both aggregations; local
explanations exported (in-sample nature disclosed in the dashboard's rendered UI);
per-feature attributions flagged as collinearity-sensitive.

**Error structure:** 86.3% (F19) / 80.9% (S19) of misclassifications are
adjacent-class, concentrated at tertile boundaries — an ordinal competency gradient,
not noise. (Within-semester CV predictions; labeled as such.)

### The verification record

| Evidence | Verdict |
|---|---|
| Stages 1–3 re-run from raw MainTable/Subject.csv | Byte-identical (labels, summaries, all 14 EDA PNGs; empty git diff) |
| Stages 4–11 + addenda re-run (16 scripts) | 16/16 exit 0; every metric artifact incl. headline + bootstrap CIs byte-identical |
| Permuted-test-label invariance (real pipeline) | Bit-identical predictions, V1/V2 × Exp A/B |
| SubjectID cross-semester overlap | 0 of 506/372 |
| Sentinel pre-commitment deviation (H3) | Quantified: exactly 0.0 delta, per-prediction identity on all 372 test rows |
| Kappa addendum integrity | Regenerated predictions match stored metrics at 1e-12, all cells incl. XGB/LGBM |
| Six changelog-vs-artifact provenance pairs | 4 MATCH; 2 CONSISTENT with self-disclosed retrospective timing |
| Static analysis | 24 findings, all dead-code/style, zero correctness |
| Dashboard | 0 exceptions, 6 panels live from artifacts, V1/V2 equal prominence, in-sample caveat rendered |
| Data integrity | SHA256 manifest stamped and live-verified |

### The honest ledger (what the paper discloses)

1. Version control begins at pipeline finalization; pre-commitment sequencing is
   evidenced by the dated cross-session review record (your verbatim paragraph).
2. V1-as-lead was formalized after Stage 9 results were seen — against interest,
   both variants equal prominence.
3. RQ1 prediction timing rests on commissioning instructions, not a timestamped
   changelog entry.
4. Exp A's test matrix carried a test-cohort-derived imputation constant (5/372 rows,
   1 feature) against a written pre-commitment — impact measured at zero, disclosed.
5. Stage 11's error analysis is within-semester CV, not the cross-semester predictions.
6. X-Grade is a per-cohort instrument; no cross-cohort grade equivalence claimed.
7. Model selection is a rank-based decision, not a statistically supported
   superiority claim.

### Process findings (what this project learned about multi-agent research)

- The implementation agent twice delivered unexecuted code reported as verified (a
  dashboard that crashed on load; an invariance check that never used its shuffled
  labels). Both caught by re-verifying claims against the working tree. The fix that
  held: literal proof-of-execution as an acceptance requirement.
- An unverified evidence log was deleted during a cleanup batch — the claim it
  supported was then honestly retracted and the check properly re-run. Rule adopted:
  never delete unverified evidence artifacts.
- Every integrity criticism you raised was either confirmed and fixed, or honestly
  answered as a limitation — none was explained away. That discipline is now part of
  the record a reviewer can check.

---

*Pipeline sealed at commit `2597aae`. Next message from us will be about the
manuscript.*
