# Research Protocol v1.0 (FROZEN)

Status: frozen. Do not modify without explicit team agreement and a
written reason logged in `results/protocol_changelog.md`. Changing
methodology after seeing results is disallowed — see Frozen Rules below.

## Research Objective

Develop and rigorously evaluate an explainable, process-aware machine
learning framework for estimating programming competency from
programming-process data, and investigate whether such models
generalize across academic cohorts.

## Research Questions

- RQ1: Can programming competency be estimated using programming-process
  behavior?
- RQ2: Which behavioral dimensions contribute most significantly to
  competency estimation?
- RQ3: Which machine learning model provides the best predictive
  performance for programming competency estimation?
- RQ4: Do process-aware competency models generalize across different
  academic semesters?
- RQ5: Can Explainable AI make competency predictions understandable
  and useful for educators?

## Datasets

ProgSnap2 F19, ProgSnap2 S19. No additional datasets, no synthetic data,
no browser-extension telemetry. Source: PSLC DataShop, datasetId=3458.

## Stage 1 — Dataset Validation

`src/stage1_validate.py`. Must pass cleanly for both F19 and S19,
including cross-semester ProblemID/AssignmentID overlap check, before
Stage 2 begins.

## Stage 2 — EDA

Performed separately for F19 and S19: grade distributions, event
distributions, compile behavior, submission behavior, missing-value
analysis, student activity analysis.

## Stage 3 — Label Generation

- Classification target: Programming Competency (Low/Medium/High) via
  quantile split of X-Grade, after inspecting the distribution. Report
  thresholds, class counts, class proportions.
- Regression target: continuous X-Grade.

## Stage 4 — Feature Engineering

Behavioral taxonomy: Debugging, Persistence, Efficiency, Progression
(see feature list in project doc / code docstrings).

## Stage 5 — Feature Strategy Selection

Strategy A (raw counts) vs. Strategy B (normalized ratios). Evaluated
with a default Random Forest classifier and regressor, independently on
F19 and S19.

**Tie-break rule (frozen):** if classification and regression agree
across both semesters, use that strategy. If not, compute average rank
across the four evaluations (F19-clf, S19-clf, F19-reg, S19-reg) and
select the better-ranked strategy. Rule fixed before results are seen.

## Stage 6 — Model Selection

Classifiers: Logistic Regression, Random Forest, XGBoost, LightGBM.
Regressors: Linear Regression, RF Regressor, XGBoost Regressor, LightGBM
Regressor. Stratified 10-fold CV for classification; k-fold (or
documented stratified-by-bins) for regression.

Metrics — classification: Accuracy, Precision, Recall, F1, macro
ROC-AUC. Regression: RMSE, MAE, R².

Statistical testing: Wilcoxon signed-rank on fold-wise scores, Holm
correction for multiple comparisons. Only statistically supported
differences are reported as improvements.

**Model tie-break rule (frozen):** if F19 and S19 independently select
the same model, use it. If not, compute average rank across
F19-clf/S19-clf/F19-reg/S19-reg and select the best-ranked architecture.
This architecture is frozen for all subsequent stages.

## Stage 7 — Hyperparameter Optimization

Optuna, on the final classifier and regressor only. Document search
space, best parameters, validation performance.

## Stage 8 — Ablation Study

On winning feature strategy + winning classifier only. Remove one
behavioral dimension at a time, measure performance drop.

**Fallback rule (frozen):** if Week 3 is behind schedule by midweek,
reduce to the two most influential dimensions by feature importance.

## Stage 9 — Cross-Semester Validation (PRIMARY RESULT)

Experiment A: train on entire F19, predict entire S19.
Experiment B: train on entire S19, predict entire F19.

Metrics: Accuracy, Precision, Recall, F1, macro ROC-AUC.

**Uncertainty (frozen):** bootstrap resampling (1,000 resamples) on test
predictions for each headline metric. Report mean + 95% CI. This is the
paper's headline number — not the CV score, not the tuned dev-set score.

## Stage 10 — Explainability

SHAP: global explanation, local explanation, behavioral-dimension
importance.

## Stage 11 — Error Analysis

Analyze the final model only: misclassified students, borderline cases,
failure patterns.

**Frozen rule:** error analysis is descriptive only. No feature,
hyperparameter, or model change is permitted after examining final
evaluation errors.

## Stage 12 — Dashboard

Research dashboard, not a product. Panels: dataset statistics, student
prediction, competency class, predicted X-Grade, SHAP explanation,
model comparison, cross-semester results. Every number computed live
from model outputs — no manually entered metrics.

## Reproducibility Checklist

Every experiment run logs: dataset version, random seed, feature
strategy, feature list, model version, hyperparameters, evaluation
metrics, statistical test results, bootstrap CIs, SHAP configuration.
Store as JSON in `results/metrics/` per run.

## What We Will NOT Do

- Fabricate results or metrics.
- Use unsupported difficulty labels without an authoritative source.
- Introduce browser-extension data into this paper.
- Modify methodology after looking at final evaluation results.
- Tune the model using test-set feedback.
- Change tie-break rules after observing performance.
