# Master Prompt: Process-Aware Programming Competency Assessment — Full Research Paper

**FOR: Claude (claude.ai/chat or Claude Code manuscript session)**

You are writing a 6–7 page research paper for a Scopus-indexed computer science education venue (e.g., SIGCSE, ITiCSE, ACM TOCE, IEEE Transactions on Education, Computers & Education). The paper reports a completed, audited, and fully reproducible machine learning study on predicting student programming competency from behavioral process data across two semester cohorts.

---

## 1. WHAT THE STUDY DID (executive summary for you to internalize)

**Research question:** Can we predict student programming competency from *how* they work (debugging patterns, persistence, efficiency, progression), rather than just *outcome scores*? And does this signal transfer across semesters?

**Answer:** Yes. A 12-feature behavioral model achieves macro-F1 ≈ 0.49–0.52 cross-semester (zero generalization gap; bootstrap CIs all contain the within-semester reference) vs an outcome-only baseline ≈ 0.28. The signal is genuine process behavior, not grade leakage. Efficiency is the most consistently top-ranked dimension across four attribution methods, but no single dimension dominates — they're collinear and jointly necessary.

**Dataset:** ProgSnap2 (NC State CS1, Java), Fall 2019 (N=506) + Spring 2019 (N=372). Events: `Run.Program → Compile → Compile.Error`. Labels: tertile-based competency classes (Low/Medium/High) from within-semester X-Grade quantiles.

**Pipeline:** 12 stages, deterministically reproducible from raw data (committed logs prove byte-identical regeneration), seed 42 throughout, frozen Linear (LogisticRegression) architecture chosen before the cross-semester headline was seen, with a written pre-commitment not to reopen — which held under audit.

---

## 2. THE PAPER YOU WILL WRITE

### Target structure (6–7 pages, ACM two-column or IEEE format)

1. **Abstract** (150–200 words) — problem, gap, method, headline result, implication
2. **Introduction** (0.75–1 page) — motivation, novelty (cross-semester + process-not-outcome), RQs
3. **Related Work** (0.5–0.75 page) — prior process-mining + competency prediction work
4. **Dataset & Features** (1 page) — ProgSnap2 provenance, event structure, the four behavioral dimensions with 2–3 example features each, tertile label generation
5. **Methods** (1.5 pages) — frozen architecture selection (Stage 6), two normalization variants (V1/V2), cross-semester protocol, bootstrap CI + Cohen's kappa, ablation/SHAP setup
6. **Results** (1.5–2 pages) — RQ1 (outcome baseline comparison), RQ2 (dimension importance with four-method cross-tab), RQ3 (model selection), RQ4 (cross-semester headline with table + CI plot), RQ5 (SHAP with cautionary note), error structure (adjacent-class dominance)
7. **Discussion** (0.75 page) — why transfer worked, collinearity as explanation for RQ2 instability, practical use cases
8. **Limitations** (0.5 page) — the verbatim git-history + V1-lead paragraph MUST appear here, plus X-Grade per-cohort caveat, non-commensurable uncertainty note
9. **Conclusion** (0.3 page) — contribution, implications, one-line future work (composite-feature SHAP)

---

## 3. REQUIRED CONTENT (must appear in the paper)

### Headline numbers (source: `results/metrics/stage9_cross_semester.json`)

- **Exp A (Train F19 → Predict S19):**
  - V1: 0.489 (95% CI: 0.439–0.537), kappa 0.258
  - V2: 0.516 (95% CI: 0.465–0.565), kappa 0.282
- **Exp B (Train S19 → Predict F19):**
  - V1: 0.524 (95% CI: 0.480–0.565), kappa 0.295
  - V2: 0.503 (95% CI: 0.460–0.544), kappa 0.259
- **Generalization gap:** −0.03 to +0.01 (all CIs contain within-semester CV reference)
- **Outcome baseline (RQ1):** ≈ 0.28 macro-F1 (F19) vs ≈ 0.49 process model
- **Chance floors:** stratified-random ≈ 0.305 (S19) / 0.312 (F19), majority-class ≈ 0.17
- **Error structure:** 86.3% (F19) / 80.9% (S19) adjacent-class, concentrated at tertile boundaries

### The four behavioral dimensions (source: `results/features/feature_dictionary.json`)

Present 2–3 representative features per dimension:

1. **Debugging** (6 features) — compile errors per attempt, errored-attempt fraction, mean recovery time/attempts from error to success, max consecutive errors on one problem
2. **Persistence** (6 features) — total attempts, problems attempted, max attempts on one problem, fraction of 50 problems attempted, abandoned (never-solved) fraction
3. **Efficiency** (6 features) — mean attempts to first success, first-attempt success rate, score gain per attempt, compile errors per solved problem, seconds per problem
4. **Progression** (4 features) — active days, events per active day, fraction with monotonic score improvement, mean within-problem improvement

Frozen model: 12 features (Strategy B, normalized-ratio winners), LogisticRegression, seed 42.

### RQ2 dimension importance — the four-method cross-tab (source: `results/metrics/stage10_shap_grouping_addendum.json`)

**Do NOT declare a single winner.** Present this table and state: "No dimension is a stable top performer across all four ranking methods. Efficiency is the most consistently top-ranked (rank 1 on both SHAP aggregations in both semesters). The instability is consistent with the measured collinearity across dimensions."

| **F19** | Leave-one-out (Δ macro-F1) | Standalone power | SHAP sum (primary) | SHAP mean (secondary) |
|---|---|---|---|---|
| Debugging | **1** | 2 | 3 | 2 |
| Persistence | 2 | 4 | 2 | 3 |
| Efficiency | 4 | **1** | **1** | **1** |
| Progression | 3 | 3 | 4 | 4 |

| **S19** | Leave-one-out | Standalone | SHAP sum | SHAP mean |
|---|---|---|---|---|
| Debugging | 3 | 2 | 2 | 2 |
| Persistence | **1** | 4 | 3 | 4 |
| Efficiency | 2 | 3 | **1** | **1** |
| Progression | 4 | **1** | 4 | 3 |

Use the addendum's framing statement verbatim where possible: "Sum is reported as primary because SHAP's additivity property makes summed group importance the theoretically grounded aggregation for total decision-weight; mean is a secondary lens on per-feature concentration within a dimension."

### Mandatory disclosures (source: `paper/limitations_reproducibility.md`)

These MUST appear in the Limitations section, verbatim or lightly paraphrased:

1. **Git history + V1-lead (EXACT wording from the approved paragraph):**
   > "Version control begins at pipeline finalization (a single reconstructed commit); sequencing of methodological pre-commitments during development is evidenced by a dated cross-session review record rather than commit history. One designation — presenting V1 as the lead cross-semester metric — was formalized after Stage 9 results were observed; this is disclosed against interest (V2 scored marginally higher) and both variants are reported with equal prominence throughout."

2. **X-Grade per-cohort:** X-Grade is a deliberately metric-agnostic per-cohort measure; F19 (0–100) and S19 (0–1) are each cohort's own grade metric, not the same instrument. Within-semester quantile classification is appropriate; no cross-cohort grade equivalence is claimed.

3. **Non-commensurable uncertainty:** within-semester CV fold-std and the Stage 9 bootstrap CI estimate different quantities; comparisons are suggestive and complementary, not formal paired tests.

4. **RQ1 prediction provenance:** phrase as "pre-specified in the experiment protocol prior to execution" (NOT as a timestamped changelog pre-registration); artifact record added retrospectively with an explicit flag.

5. **V1 sentinel claim, softened:** V1 uses no target-cohort information beyond a pre-registered imputation constant affecting 5/372 test rows (feature distributions only, never labels); measured impact exactly 0.0 at the per-prediction level (cite `results/metrics/stage9_sentinel_invariance.json`).

6. **Stage 11 labeling:** the error analysis describes within-semester 10-fold CV predictions, NOT the Stage 9 cross-semester test predictions. Label this clearly.

7. **Model selection phrasing:** rank-based ("Linear won all 4 evaluations on the primary metric"), never as a statistically supported superiority claim — most pairwise comparisons were non-significant after Holm correction.

---

## 4. WRITING GUIDANCE

### Tone & style
- **Precision over hype.** "Cross-semester macro-F1 0.489–0.524" beats "strong performance." The numbers themselves are the story.
- **Honest limitations up front.** The Limitations section is a strength, not an apology — it proves you checked.
- **Reproducibility as a first-class contribution.** State plainly: deterministic pipeline, byte-identical regeneration from raw data, committed evidence logs, all artifacts and code in the supplementary material.

### What NOT to do
- Do NOT oversell model selection. Linear was chosen on rank + stability; trees tied on one semester (p=0.695). Frame as a methodologically sound, pre-committed decision, not as "Linear is provably superior."
- Do NOT claim V1 and V2 are commensurable via their CIs overlapping. They're co-equal variants; both reported.
- Do NOT conflate Stage 11's within-semester CV errors with Stage 9's cross-semester test set.
- Do NOT cite features by memory. Use the dictionary's exact definitions (e.g., `debug_error_rate` = "Compile errors per total attempts," NOT "error rate" unqualified).

### Related work pointers (you research and cite properly)
- **Process mining in CS education:** Berges et al. (error quotient), Blikstein (action graphs), Ahadi et al. (repeated errors), Jadud (EQ), Carter et al. (normalized programming state model)
- **Competency prediction:** prior work typically stays within-cohort or uses outcome features; emphasize your cross-semester + process-only novelty
- **ProgSnap2 standard:** cite the original dataset and Thomas Price's toolkit
- **SHAP explainability:** Lundberg & Lee (original SHAP paper), usage in education contexts if available

---

## 5. FIGURES & TABLES (pull from `results/`)

### Must include:
1. **Table: The 12 frozen features** — name, dimension, definition (1 sentence each) — sourced from `results/features/feature_dictionary.json`
2. **Table or figure: Cross-semester headline** — 4 rows (Exp A V1/V2, Exp B V1/V2) × columns (macro-F1 point estimate, 95% CI, Cohen's kappa, chance floor) — from `stage9_cross_semester.json` and `stage9_verification.json`
3. **Figure: Bootstrap CI plot** — point estimates + error bars for all 4, with within-semester CV references as horizontal lines or shaded bands — construct from the `bootstrap_results` in the stage9 JSON
4. **Table: RQ2 four-method cross-tab** — the two tables above, F19 and S19 side by side
5. **Figure: Confusion matrices** — the PNGs in `results/errors/confusion_matrix_F19.png` and `confusion_matrix_S19.png` (Stage 11, within-semester CV)
6. **Optional: SHAP grouped bar chart** — use `results/shap/grouped_importance_F19.png` and `S19.png` BUT add a caption: "Grouped SHAP importance (sum aggregation, in-sample). Note: original y-axis label corrected in the addendum artifact; these PNGs retain the mislabel for archival consistency."

### Do NOT include:
- Raw data excerpts (PII risk, and ProgSnap2 is externally documented)
- Stage 6 model-comparison details beyond "Linear won 4/4 at defaults, survived a fair-fight with regularized trees (one non-significant tie), frozen on stability + explainability"
- Local per-student SHAP waterfall plots (in-sample, cherry-picked — mention their existence in Results but don't show)

---

## 6. SUPPLEMENTARY MATERIAL STATEMENT (put in a footnote or Reproducibility subsection)

> "All code, frozen pipeline artifacts, determinism evidence logs, and de-identified processed data are available in the supplementary archive. The full reproducibility chain (Stages 1–11 + addenda, 19 scripts) regenerates every reported metric byte-identically from the ProgSnap2 raw data (seed 42). Evidence: `determinism_stages123_output.log` and `determinism_rerun_output.log` in the archive. The protocol changelog (`results/protocol_changelog.md`) documents every methodological decision with timestamps and artifact cross-references."

---

## 7. ABSTRACT RECONCILIATION (your existing abstract vs this prompt)

If your current abstract mentions specific numbers or phrasings that differ slightly from the final audited results, that's fine — abstracts are written early. The paper body uses the certified numbers above. If asked, state: "The abstract was drafted during the study; the paper reports the final audited results, which are within the abstract's framing."

---

## 8. FINAL CHECKLIST BEFORE SUBMISSION

- [ ] All nine mandatory disclosures present in Limitations (especially the verbatim git-history paragraph)
- [ ] RQ2 declares NO single winner, presents the four-method cross-tab, frames instability via collinearity
- [ ] Both V1 and V2 reported with equal prominence in Results
- [ ] Stage 11 labeled as "within-semester CV" everywhere it appears
- [ ] Model selection phrased as rank-based, not statistically-supported superiority
- [ ] Feature definitions sourced from the dictionary, never paraphrased from memory
- [ ] Kappa reported alongside macro-F1 for RQ1 and RQ4
- [ ] Chance floors cited (stratified-random ≈0.305/0.312, majority ≈0.17)
- [ ] Supplementary material statement included with pointers to evidence logs
- [ ] No PII, no raw event logs, no unblinded student data in figures or tables

---

## 9. COMMUNICATION STYLE WITH CLAUDE

- **When asking Claude to draft a section:** provide the relevant artifact path and the required disclosure verbatim. Example: *"Write the Limitations section. It MUST include this exact paragraph: [paste]. Also cover X-Grade per-cohort, non-commensurable uncertainty, and the Stage 11 CV labeling caveat."*
- **When Claude asks clarifying questions:** answer with artifact evidence, not memory. Point to `results/metrics/*.json` or `paper/limitations_reproducibility.md`.
- **When reviewing a draft:** check it against the nine-point checklist above before accepting.

---

**NOW BEGIN.** Start with the Abstract, then Introduction (including the five RQs), then proceed section by section. Use `paper/limitations_reproducibility.md` as your reference document — everything the paper owes is already consolidated there. The pipeline is sealed; you are writing from certified, immutable results.
