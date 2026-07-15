#!/bin/bash
# Stages 1-3 determinism check: re-run validation, EDA, and label generation
# from raw MainTable.csv/Subject.csv and let git diff be the verdict.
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

echo "STAGES 1-3 DETERMINISM CHECK started $(date)"
run_stage src/stage1_validate.py --f19 data/raw/F19 --s19 data/raw/S19
run_stage src/stage2_eda.py --f19 data/raw/F19 --s19 data/raw/S19
run_stage src/stage3_labels.py --f19 data/raw/F19 --s19 data/raw/S19

echo ""
echo "########## VERDICT: git diff after stages 1-3 re-run ##########"
git status --short data/processed/ results/eda/ results/labels/
echo "--- diff stat ---"
git diff --stat -- data/processed/ results/eda/ results/labels/
echo ""
echo "--- label CSVs byte-check (must be EMPTY = identical) ---"
git diff --stat -- data/processed/f19_labels.csv data/processed/s19_labels.csv
echo "--- eda_summary.json byte-check (must be EMPTY = identical) ---"
git diff --stat -- results/eda/eda_summary.json
echo "--- label_summary.json byte-check (must be EMPTY = identical) ---"
git diff --stat -- results/labels/label_summary.json
echo ""
echo "STAGES 1-3 DETERMINISM CHECK finished $(date)"
