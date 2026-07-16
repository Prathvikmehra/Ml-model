# Artifact Package for the Paper Draft — Verbatim Corrections (2026-07-15)

*Response to your three flagged gaps: (1) Table 1 verbatim feature dictionary,
(2) Table 5 per-cell within-CV comparators, (3) figure files. Everything below is
read directly from the sealed artifacts — file and line-level sources given.*

---

## 1. Table 1 — the twelve frozen features, VERBATIM

Source: `results/metrics/stage6_model_selection.json → feature_list` (the frozen
order) cross-referenced with `results/features/feature_dictionary.json` (verbatim
dimension/type/definition fields). Replace your reconstructed Table 1 with exactly
this:

| # | Feature | Dimension | Type | Definition (verbatim from dictionary) |
|---|---------|-----------|------|----------------------------------------|
| 1 | `debug_error_rate` | Debugging | normalized_ratio | Compile errors per total attempts |
| 2 | `debug_errored_attempt_frac` | Debugging | normalized_ratio | Fraction of attempts that resulted in a compile error |
| 3 | `persist_mean_attempts_per_problem` | Persistence | normalized_ratio | Mean attempts per problem |
| 4 | `persist_frac_problems_attempted` | Persistence | normalized_ratio | Fraction of the 50 problems attempted |
| 5 | `persist_abandoned_frac` | Persistence | normalized_ratio | Fraction of attempted problems never solved |
| 6 | `eff_first_attempt_success_rate` | Efficiency | normalized_ratio | Fraction of problems solved on first attempt |
| 7 | `eff_score_gain_per_attempt` | Efficiency | normalized_ratio | Mean score gain per attempt within a problem |
| 8 | `eff_compile_errors_per_solved` | Efficiency | normalized_ratio | Total compile errors divided by problems solved |
| 9 | `prog_events_per_active_day` | Progression | normalized_ratio | Total events divided by active days |
| 10 | `prog_score_monotonic_frac` | Progression | normalized_ratio | Fraction of problems with non-decreasing score |
| 11 | `prog_mean_within_problem_improvement` | Progression | normalized_ratio | Mean last_score - first_score per problem |
| 12 | `solved_any` | *(auxiliary — no dimension)* | binary indicator | 1 if the student solved at least one problem; derived at the imputation stage as `persist_abandoned_frac < 1.0` |

**Three corrections your reconstruction likely needs:**

1. **Dimension counts are 2/3/3/3 + 1, not 6/6/6/4.** The full dictionary has 22
   engineered features (6 Debugging, 6 Persistence, 6 Efficiency, 4 Progression),
   but the FROZEN model uses only the 11 normalized-ratio features (Strategy B) plus
   `solved_any`. In the model: Debugging 2, Persistence 3, Efficiency 3,
   Progression 3, auxiliary 1. If your Dataset & Features section presents the
   4-dimension taxonomy with example features, that's the 22-feature taxonomy —
   fine — but Table 1 (the frozen model) must list exactly these 12.
2. **`solved_any` has NO dimension assignment.** It is not in the feature
   dictionary at all — it was added as an auxiliary indicator during the imputation
   stage. This matters for RQ2: the SHAP grouping addendum reports its |SHAP| mass
   as "unmapped" (F19: 0.0; S19: 0.0181) rather than assigning it to a dimension.
   The paper must not silently fold it into a dimension either.
3. **`debug_error_rate` definition is exactly "Compile errors per total attempts"**
   — a count ratio that can exceed 1 (one compile can emit multiple error messages;
   observed max 3.56 F19 / 4.0 S19). Do not describe it as a bounded rate or
   percentage anywhere in prose. Its bounded companion,
   `debug_errored_attempt_frac`, is feature #2 and IS a true fraction.

---

## 2. Table 5 — per-cell within-semester CV comparators

Source: `results/metrics/stage9_cross_semester.json`, keys
`<Exp>.<variant>.Linear_within_reference` and `Linear_generalization_gap`
(gap = within-CV reference − cross-semester point estimate; positive = cross-semester
scored LOWER than within). Full precision below; round to 3 decimals in the table:

| Experiment | Variant | Cross-semester macro-F1 | Within-CV reference | Gap (within − cross) |
|---|---|---|---|---|
| Exp A (F19→S19) | V1 | 0.488781483175946 | 0.499345120959840 (S19 CV) | +0.010563637783894 |
| Exp A (F19→S19) | V2 | 0.516078934403251 | 0.499345120959840 (S19 CV) | −0.016733813443411 |
| Exp B (S19→F19) | V1 | 0.523849575976894 | 0.491605424234980 (F19 CV) | −0.032244151741914 |
| Exp B (S19→F19) | V2 | 0.503089349835138 | 0.491605424234980 (F19 CV) | −0.011483925600158 |

Notes for the table caption:
- The comparator for Exp A is the **S19** within-semester 10-fold CV mean (the test
  cohort's own within-semester performance); for Exp B it is the **F19** CV mean.
  There are only two distinct reference values — one per test cohort.
- Sign convention: three of four gaps are NEGATIVE (cross-semester scored *higher*
  than the within-CV reference); only Exp A V1 is positive (+0.011). Rounded: +0.011,
  −0.017, −0.032, −0.011.
- Keep the mandatory caveat attached: fold-std of the CV reference and the bootstrap
  CI of the cross-semester estimate are not commensurable; the tabulated gap is
  descriptive, and the inferential claim rests on each bootstrap CI containing the
  reference value.

---

## 3. Figures — files to embed from `results/`

All final, sealed, regeneration-verified byte-identical:

| Paper figure | File(s) | Caption must include |
|---|---|---|
| Confusion matrices | `results/errors/confusion_matrix_F19.png`, `confusion_matrix_S19.png` | "Within-semester 10-fold CV predictions of the frozen model" (NOT cross-semester) |
| SHAP grouped importance | `results/shap/grouped_importance_F19.png`, `grouped_importance_S19.png` | "Sum aggregation, in-sample. The y-axis label reads mean(\|SHAP value\|); the plotted quantity is the within-dimension SUM of per-feature mean-absolute-SHAP — corrected in the addendum artifact (stage10_shap_grouping_addendum.json); PNGs retain the original label for archival consistency." |
| Bootstrap CI plot | *(does not exist as a PNG — must be built)* | Construct from `stage9_cross_semester.json`: 4 point estimates (Table 5 above), CI bounds V1-A [0.439, 0.537], V2-A [0.465, 0.565], V1-B [0.480, 0.565], V2-B [0.460, 0.544], with the two within-CV references (0.4993 for Exp A cells, 0.4916 for Exp B cells) drawn as reference lines |

If you produce the CI plot yourself from these numbers, use exactly the values above;
alternatively ask us and we will generate it from the artifact with matplotlib and
send the PNG.

---

## 4. Confirmations of what you got right (no action needed)

- All Table 4/5/6 headline numbers, kappa values, chance floors, and error-structure
  percentages you used match the sealed artifacts — re-verified on our side today.
- Holding the line on "mention but don't show" for local SHAP waterfalls: correct.
- Your live-verified citations approach (Jadud, Carter, Price/ProgSnap2,
  Edwards & Murali/CodeWorkout, Blikstein, Ahadi, Lundberg & Lee): correct list for
  this paper; no additions required from our side.
- Flagging your own reconstructed Table 1 rather than passing it off as
  artifact-sourced: exactly the discipline this project runs on. It did in fact need
  correction (dimension counts and `solved_any`, per Section 1).

## 5. Remaining asks to you

1. Swap in Table 1 verbatim (Section 1) and confirm the dimension-count fix
   propagates anywhere the draft says how many features each dimension contributes.
2. Tabulate Table 5 with the per-cell comparators (Section 2), keeping the
   non-commensurability caveat in the caption.
3. Tell us whether you want the bootstrap CI plot generated on our side.
4. Return the revised draft; we will run the Section-8 checklist from the master
   prompt against it before it goes anywhere.
