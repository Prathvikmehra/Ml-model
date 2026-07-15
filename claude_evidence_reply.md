# Evidence Reply — Verification Pass (2026-07-15)

All six items below are literal pasted output from the working tree, produced today by
`src/evidence_pass.py` (new, stdout-only — writes nothing to results/ or data/) and by
git itself. Where a claim could not be shown as code-change evidence, it is answered
honestly (see item 2: the answer is **no**).

---

## Item 1 — Permuted-label leakage test: full source + actual console output

**Test source (the relevant function is `item1_permuted_label_test` in
`src/evidence_pass.py`; it imports the REAL headline pipeline):**

```python
sys.path.insert(0, "src")
from stage9_cross_semester import process_experiment  # the REAL headline pipeline

def item1_permuted_label_test(f19, s19, label_map, strategy_b):
    y_f19 = f19["competency_class"].map(label_map).values
    y_s19 = s19["competency_class"].map(label_map).values
    X_f19 = f19[strategy_b].values
    X_s19 = s19[strategy_b].values
    for exp_name, (X_tr, y_tr, X_te, y_te) in {
        "Exp_A_TrainF19_TestS19": (X_f19, y_f19, X_s19, y_s19),
        "Exp_B_TrainS19_TestF19": (X_s19, y_s19, X_f19, y_f19),
    }.items():
        res_true = process_experiment(X_tr, y_tr, X_te, y_te, return_preds=True)
        y_perm = np.random.RandomState(SEED).permutation(y_te)
        res_perm = process_experiment(X_tr, y_tr, X_te, y_perm, return_preds=True)
        for v in ["V1_naive_transfer", "V2_within_semester_standardized"]:
            p_true = np.asarray(res_true[v]["Linear"]["predictions"])
            p_perm = np.asarray(res_perm[v]["Linear"]["predictions"])
            identical = bool(np.array_equal(p_true, p_perm))
            assert identical, "LEAKAGE: predictions changed under permuted test labels!"
```

**Actual console output (`.venv\Scripts\python.exe src\evidence_pass.py`):**

```
ITEM 1 — PERMUTED-LABEL LEAKAGE TEST (real process_experiment, run live)
========================================================================

Exp_A_TrainF19_TestS19: n_test = 372
  y_test true (first 15):     [0, 0, 1, 0, 1, 2, 0, 2, 1, 0, 1, 2, 2, 1, 0]
  y_test permuted (first 15): [1, 2, 0, 2, 0, 1, 0, 2, 0, 0, 1, 1, 0, 2, 0]
  [V1_naive_transfer]
    preds under TRUE labels (first 15):     [0, 1, 0, 0, 0, 2, 0, 2, 1, 0, 0, 0, 2, 1, 1]
    preds under PERMUTED labels (first 15): [0, 1, 0, 0, 0, 2, 0, 2, 1, 0, 0, 0, 2, 1, 1]
    np.array_equal(all 372 predictions): True
  [V2_within_semester_standardized]
    preds under TRUE labels (first 15):     [0, 2, 0, 0, 1, 2, 0, 2, 1, 0, 0, 0, 1, 1, 1]
    preds under PERMUTED labels (first 15): [0, 2, 0, 0, 1, 2, 0, 2, 1, 0, 0, 0, 1, 1, 1]
    np.array_equal(all 372 predictions): True

Exp_B_TrainS19_TestF19: n_test = 506
  y_test true (first 15):     [0, 2, 0, 0, 0, 2, 0, 1, 0, 2, 1, 0, 1, 2, 1]
  y_test permuted (first 15): [0, 1, 2, 1, 0, 1, 1, 1, 1, 1, 1, 2, 2, 0, 1]
  [V1_naive_transfer]
    preds under TRUE labels (first 15):     [1, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 2, 2]
    preds under PERMUTED labels (first 15): [1, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 2, 2]
    np.array_equal(all 506 predictions): True
  [V2_within_semester_standardized]
    preds under TRUE labels (first 15):     [0, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 2, 2]
    preds under PERMUTED labels (first 15): [0, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 2, 2]
    np.array_equal(all 506 predictions): True

ITEM 1 RESULT: all 4 prediction vectors bit-identical under true vs permuted test
labels -> test labels cannot influence predictions.
```

---

## Item 2 — Sentinel handling: was the Stage 9 code changed? **NO.**

**Direct answer: No.** The Stage 9 headline code path is unchanged — Experiment A
still consumes `data/processed/s19_features_imputed.csv`, whose sentinels were
computed from S19 (the test cohort). What was added: (a) a separate quantification
script (`src/stage9_sentinel_invariance.py`, new file, untracked) that re-runs Exp A
with train-derived (F19-rule) sentinels and writes its own artifact; (b) a changelog
disclosure entry. The headline artifact and pipeline were deliberately NOT modified,
consistent with the frozen-protocol rule that results are never regenerated
post-freeze; the deviation is disclosed and its impact quantified (item 3 proves the
impact is literally zero at the per-prediction level).

**The complete diff of the headline script vs HEAD** (`git diff HEAD --
src/stage9_cross_semester.py`) — only two changes, neither touching imputation:
a `return_preds` flag (used by the leakage test, default off, existing outputs
untouched) and an idempotence guard on the changelog append:

```diff
-def process_experiment(X_train_raw, y_train, X_test_raw, y_test):
+def process_experiment(X_train_raw, y_train, X_test_raw, y_test, return_preds=False):
     # V1: fit scaler on train, apply to both
     scaler_v1 = StandardScaler().fit(X_train_raw)
     ...
                 "bootstrap": boot_res,
                 "bootstrap_flags": flags
             }
+            if return_preds:
+                exp_results[v_name][m_name]["predictions"] = preds

     return exp_results
 ...
-    with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
-        f.write(changelog_append)
+    with open("results/protocol_changelog.md", "r", encoding="utf-8") as f:
+        existing_log = f.read()
+
+    if changelog_append not in existing_log:
+        with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
+            f.write(changelog_append)
```

`src/stage5a_check.py` (the script that produced the original S19-rule sentinels) is
also unchanged vs HEAD (`git diff HEAD -- src/stage5a_check.py` is empty).

---

## Item 3 — Per-subject predictions for the 5 affected rows, both sentinel rules

**Actual console output:**

```
ITEM 3 — PER-SUBJECT PREDICTIONS FOR THE 5 SENTINEL-IMPUTED S19 ROWS
========================================================================

S19 rows with any NaN in the unimputed features: 5
  SubjectID 61d584107d2d965b4bc26d8c9958b518: NaN in ['eff_mean_attempts_to_first_success', 'eff_compile_errors_per_solved']
  SubjectID 8c9ffefacf5fdeb898460f35ce928ad0: NaN in ['debug_mean_recovery_attempts', 'debug_mean_recovery_seconds', 'eff_mean_attempts_to_first_success', 'eff_compile_errors_per_solved']
  SubjectID cfcfc30e3761dbef9fa08c44799f5ae5: NaN in ['debug_mean_recovery_attempts', 'debug_mean_recovery_seconds', 'eff_mean_attempts_to_first_success', 'eff_compile_errors_per_solved']
  SubjectID f416d0fbce436dde50730df3a12bba3b: NaN in ['debug_mean_recovery_attempts', 'debug_mean_recovery_seconds', 'eff_mean_attempts_to_first_success', 'eff_compile_errors_per_solved']
  SubjectID 901e70da072bc616caa6337421abe4ae: NaN in ['debug_mean_recovery_attempts', 'debug_mean_recovery_seconds', 'eff_mean_attempts_to_first_success', 'eff_compile_errors_per_solved']
NaN columns that are IN the frozen 12-feature model: ['eff_compile_errors_per_solved']

In-model sentinel values -> original (S19-rule): 51.0 | alternative (F19-rule): 44.516129

Per-subject predictions for the 5 affected subjects (sentinel A = original S19-rule / B = alternative F19-rule):
SubjectID                            true    V1-A    V1-B    V2-A    V2-B    flipped?
-------------------------------------------------------------------------------------
61d584107d2d965b4bc26d8c9958b518     Low     Low     Low     Low     Low     no
8c9ffefacf5fdeb898460f35ce928ad0     Low     Low     Low     Low     Low     no
cfcfc30e3761dbef9fa08c44799f5ae5     Low     Low     Low     Low     Low     no
f416d0fbce436dde50730df3a12bba3b     Low     Low     Low     Low     Low     no
901e70da072bc616caa6337421abe4ae     Low     Low     Low     Low     Low     no

All 372 V1 predictions identical between sentinel rules: True
All 372 V2 predictions identical between sentinel rules: True
Any of the 5 affected subjects flipped: False
macro-F1 V1: A=0.488781483175946 B=0.488781483175946 delta=0.0
macro-F1 V2: A=0.5160789344032507 B=0.5160789344032507 delta=0.0

ITEM 3 RESULT: 'delta 0.0' is per-prediction identity, not offsetting flips.
```

(SubjectIDs above are the dataset's own anonymized hashes, as distributed by
PSLC DataShop.) The 0.0 delta is NOT coincidental cancellation: all 5 affected
subjects predict Low under every combination, and the full 372-length prediction
vectors are element-wise identical between sentinel rules for both V1 and V2. All
five are never-solvers whose signal is dominated by the `solved_any=0` indicator, so
the sentinel magnitude (51.0 vs 44.5) does not move any decision boundary.

---

## Item 4 — SubjectID set-overlap computation, live output

```
ITEM 4 — SUBJECTID SET-OVERLAP COMPUTATION (live)
========================================================================
len(f19_ids) = 506
len(s19_ids) = 372
len(f19_ids & s19_ids) = 0
overlapping IDs: (none)
```

Computed from `data/processed/f19_labels.csv` and `s19_labels.csv` with Python set
intersection (source in `src/evidence_pass.py`, `item4_disjointness`).

---

## Item 5 — SHA256 manifest: stored contents + live recomputation

There is **no standalone manifest file** — the manifest is embedded as the
`repro_addendum_2026-07-15` key inside 4 metrics JSONs (`outcome_baseline.json`,
`model_freeze_sanity.json`, `stage8_ablation.json`, `stage8b_dimension_standalone.json`).
Stored block + live recomputation:

```
Stored block (outcome_baseline.json):
{
  "seed": 42,
  "library_versions": {
    "python": "3.12.9",
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "sklearn": "1.9.0",
    "xgboost": "3.3.0",
    "lightgbm": "4.6.0"
  },
  "input_files_sha256": {
    "data/processed/f19_features_imputed.csv": "d3aaf0da62556723024279b3161553d024a14340601dbfa20a15d6f3f21e1c6d",
    "data/processed/s19_features_imputed.csv": "ad876a6fa63799ba0b17b9e4ee371359f8733df645279068157dd32f0c2f6b4a",
    "data/processed/f19_labels.csv": "fa9dfcdd3ec59c19b4d03579a7ec3f8b5ad381a4f09ddce0d0e57718cf589f45",
    "data/processed/s19_labels.csv": "67e70ec6928c6fc39a2447bc8d6f2f0db8ced0aaf07872b6b35b7a3425ac1e44"
  },
  "note": "added retrospectively 2026-07-15 per audit M3; original runs 2026-07-13/14"
}

Live recomputation of the same hashes:
  data/processed/f19_features_imputed.csv
    live:   d3aaf0da62556723024279b3161553d024a14340601dbfa20a15d6f3f21e1c6d
    stored: d3aaf0da62556723024279b3161553d024a14340601dbfa20a15d6f3f21e1c6d
    match: True
  data/processed/s19_features_imputed.csv
    live:   ad876a6fa63799ba0b17b9e4ee371359f8733df645279068157dd32f0c2f6b4a
    stored: ad876a6fa63799ba0b17b9e4ee371359f8733df645279068157dd32f0c2f6b4a
    match: True
  data/processed/f19_labels.csv
    live:   fa9dfcdd3ec59c19b4d03579a7ec3f8b5ad381a4f09ddce0d0e57718cf589f45
    stored: fa9dfcdd3ec59c19b4d03579a7ec3f8b5ad381a4f09ddce0d0e57718cf589f45
    match: True
  data/processed/s19_labels.csv
    live:   67e70ec6928c6fc39a2447bc8d6f2f0db8ced0aaf07872b6b35b7a3425ac1e44
    stored: 67e70ec6928c6fc39a2447bc8d6f2f0db8ced0aaf07872b6b35b7a3425ac1e44
    match: True

ITEM 5 RESULT: all live hashes match stored manifest: True
```

Note the hash caveat honestly: these hashes were stamped 2026-07-15 (retrospectively,
flagged as such in the stored note). They prove the data files are unchanged since
stamping and that the kappa-addendum equality assertions (which regenerated
predictions from these same files and matched stored metrics at atol=1e-12, including
the XGBoost/LightGBM rows) ran against this exact data. They cannot retroactively
prove the 2026-07-13/14 originals used byte-identical files — the 1e-12 metric
reproduction is the evidence for that.

---

## Item 6 — Repo continuity

```
=== git log --oneline -20 ===
4bfdf71 Fix: seed SHAP background subsample for full determinism
9b9b945 Initial commit: full 12-stage pipeline, results, and protocol changelog (post-final-audit)

=== git remote -v ===
origin  https://github.com/<redacted-owner>/Ml-model.git (fetch)
origin  https://github.com/<redacted-owner>/Ml-model.git (push)

=== git branch ===
* main
```

(Remote owner name redacted from this document per our no-PII policy; the remote
exists and is the project's GitHub repository.)

**Explicit continuity statement:** this session operates on the same repo, branch
(`main`), and commit history as the original work. The entire Stage 1–12 pipeline,
its results, and the protocol changelog were committed in `9b9b945`; `4bfdf71` added
the SHAP seeding fix. Everything from the 2026-07-15 audit cycle (audit report, work
order, all fixes, all addenda, backups, and this evidence pass) exists as uncommitted
working-tree changes on top of `4bfdf71` — `git status` lists exactly the audited
files. There is no second checkout; the one caveat to state is inherent: continuity
before `9b9b945` (i.e., during Stages 1–9 development) predates version control and
rests on the artifact self-consistency evidence (fold-level bit-identity between
independently-run stages, the 1e-12 reproductions), not on git history.

---

## Where the skepticism was warranted — summary

- Item 2: the report's wording ("the paper's claim will be softened") indeed meant
  **prose caveat + quantification artifact, not a code change**. Now stated plainly.
- Item 5: there is no standalone manifest file, and the hashes are retrospective —
  the stronger evidence for environment/data continuity is the 1e-12 metric
  reproduction, not the stamp itself.
- Item 6: git history only begins at the post-pipeline initial commit; pre-commit
  provenance is inferential (artifact cross-consistency), not versioned.

Everything else reproduced exactly as claimed, live, today.
