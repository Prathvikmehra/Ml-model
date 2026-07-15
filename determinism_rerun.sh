#!/bin/bash
# Part A determinism re-run: re-execute metric-bearing stages 4-11 (+ addenda)
# and let git diff be the verdict. Run from repo root.
PY=.venv/Scripts/python.exe
set -o pipefail

run_stage() {
  echo ""
  echo "########## RUNNING $* ##########"
  "$PY" "$@" 2>&1 | tail -12
  local code=$?
  echo "EXIT CODE: $code"
  if [ $code -ne 0 ]; then
    echo "STOP: $1 failed with exit code $code"
    exit $code
  fi
}

echo "DETERMINISM RE-RUN started $(date)"
run_stage src/stage4_features.py --f19 data/raw/F19 --s19 data/raw/S19
run_stage src/stage5a_check.py --f19 data/raw/F19 --s19 data/raw/S19
run_stage src/stage5_feature_strategy.py
run_stage src/stage6_model_selection.py
run_stage src/stage6b_baselines.py
run_stage src/stage7_tuning.py
run_stage src/stage8_ablation.py
run_stage src/stage8b_dimension_standalone.py
run_stage src/stage9_cross_semester.py
run_stage src/stage9_verify.py
run_stage src/stage10_shap.py
run_stage src/stage10_kappa_addendum.py
run_stage src/stage6b_holm_addendum.py
run_stage src/repro_stamp_addendum.py
run_stage src/stage11_error_analysis.py
run_stage src/stage10_shap_grouping_addendum.py

echo ""
echo "########## VERDICT: git diff after full re-run ##########"
git status --short results/ data/processed/
echo "--- diff stat ---"
git diff --stat -- results/ data/processed/
echo ""
echo "DETERMINISM RE-RUN finished $(date)"
