"""
Evidence pass for the outside reviewer (2026-07-15).

Produces LITERAL evidence for the six verification demands. This script is
strictly read-only with respect to every existing artifact: it writes nothing
to results/ or data/ — pure stdout.

Run: .venv\\Scripts\\python.exe src\\evidence_pass.py
"""
import json
import hashlib
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, "src")
from stage9_cross_semester import process_experiment  # the REAL headline pipeline

SEED = 42
BAR = "=" * 72


def load_all():
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    f19_labels = pd.read_csv("data/processed/f19_labels.csv")
    s19_labels = pd.read_csv("data/processed/s19_labels.csv")
    with open("results/metrics/stage9_cross_semester.json") as f:
        stage9 = json.load(f)
    label_map = stage9["metadata"]["label_map"]
    strategy_b = stage9["metadata"]["feature_list"]
    return f19, s19, f19_labels, s19_labels, label_map, strategy_b


def item1_permuted_label_test(f19, s19, label_map, strategy_b):
    print(BAR)
    print("ITEM 1 — PERMUTED-LABEL LEAKAGE TEST (real process_experiment, run live)")
    print(BAR)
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
        print(f"\n{exp_name}: n_test = {len(y_te)}")
        print(f"  y_test true (first 15):     {y_te[:15].tolist()}")
        print(f"  y_test permuted (first 15): {y_perm[:15].tolist()}")
        for v in ["V1_naive_transfer", "V2_within_semester_standardized"]:
            p_true = np.asarray(res_true[v]["Linear"]["predictions"])
            p_perm = np.asarray(res_perm[v]["Linear"]["predictions"])
            identical = bool(np.array_equal(p_true, p_perm))
            print(f"  [{v}]")
            print(f"    preds under TRUE labels (first 15):     {p_true[:15].tolist()}")
            print(f"    preds under PERMUTED labels (first 15): {p_perm[:15].tolist()}")
            print(f"    np.array_equal(all {len(p_true)} predictions): {identical}")
            assert identical, "LEAKAGE: predictions changed under permuted test labels!"
    print("\nITEM 1 RESULT: all 4 prediction vectors bit-identical under true vs "
          "permuted test labels -> test labels cannot influence predictions.")


def item3_per_subject_sentinel(f19, s19_imputed, f19_labels, s19_labels, label_map, strategy_b):
    print("\n" + BAR)
    print("ITEM 3 — PER-SUBJECT PREDICTIONS FOR THE 5 SENTINEL-IMPUTED S19 ROWS")
    print(BAR)
    s19_unimp = pd.read_csv("data/processed/s19_features.csv")
    f19_unimp = pd.read_csv("data/processed/f19_features.csv")

    nan_mask = s19_unimp.isna().any(axis=1)
    nan_rows = s19_unimp[nan_mask]
    print(f"\nS19 rows with any NaN in the unimputed features: {len(nan_rows)}")
    for _, row in nan_rows.iterrows():
        cols = s19_unimp.columns[row.isna()].tolist()
        print(f"  SubjectID {row['SubjectID']}: NaN in {cols}")
    in_model_nan_cols = [c for c in s19_unimp.columns[s19_unimp.isna().any()] if c in strategy_b]
    print(f"NaN columns that are IN the frozen 12-feature model: {in_model_nan_cols}")

    # Matrix A: original (S19-derived sentinels) — exactly what the headline used
    X_test_A = s19_imputed[strategy_b].values

    # Matrix B: F19-rule sentinels (1.5 * F19 max), replicating stage9_sentinel_invariance.py
    s19_reimp = s19_unimp.copy()
    for col in s19_unimp.columns[s19_unimp.isna().any()]:
        sentinel = 1.5 * f19_unimp[col].max()
        s19_reimp[col] = s19_reimp[col].fillna(sentinel)
        if col in strategy_b:
            orig_sent = float(s19_imputed.loc[nan_mask, col].iloc[0])
            print(f"\nIn-model sentinel values -> original (S19-rule): {orig_sent}"
                  f" | alternative (F19-rule): {float(sentinel):.6f}")
    s19_reimp["solved_any"] = (s19_reimp["persist_abandoned_frac"] < 1.0).astype(int)
    X_test_B = s19_reimp[strategy_b].values

    y_train = f19_labels["competency_class"].map(label_map).values
    y_test = s19_labels["competency_class"].map(label_map).values
    X_train = f19[strategy_b].values
    inv_map = {0: "Low", 1: "Medium", 2: "High"}

    preds = {}
    for tag, X_te in [("A_S19rule", X_test_A), ("B_F19rule", X_test_B)]:
        # V1: scaler fit on train only
        sc = StandardScaler().fit(X_train)
        m = LogisticRegression(max_iter=1000, random_state=SEED).fit(sc.transform(X_train), y_train)
        preds[("V1", tag)] = m.predict(sc.transform(X_te))
        # V2: within-semester standardization
        sc_tr = StandardScaler().fit(X_train)
        sc_te = StandardScaler().fit(X_te)
        m2 = LogisticRegression(max_iter=1000, random_state=SEED).fit(sc_tr.transform(X_train), y_train)
        preds[("V2", tag)] = m2.predict(sc_te.transform(X_te))

    print(f"\nPer-subject predictions for the {len(nan_rows)} affected subjects "
          "(sentinel A = original S19-rule / B = alternative F19-rule):")
    header = f"{'SubjectID':<36} {'true':<7} {'V1-A':<7} {'V1-B':<7} {'V2-A':<7} {'V2-B':<7} flipped?"
    print(header)
    print("-" * len(header))
    any_flip = False
    idx = np.where(nan_mask.values)[0]
    for i in idx:
        sid = str(s19_unimp.iloc[i]["SubjectID"])
        t = inv_map[y_test[i]]
        v1a, v1b = inv_map[preds[('V1', 'A_S19rule')][i]], inv_map[preds[('V1', 'B_F19rule')][i]]
        v2a, v2b = inv_map[preds[('V2', 'A_S19rule')][i]], inv_map[preds[('V2', 'B_F19rule')][i]]
        flip = (v1a != v1b) or (v2a != v2b)
        any_flip |= flip
        print(f"{sid:<36} {t:<7} {v1a:<7} {v1b:<7} {v2a:<7} {v2b:<7} {'YES' if flip else 'no'}")

    v1_all_eq = bool(np.array_equal(preds[('V1', 'A_S19rule')], preds[('V1', 'B_F19rule')]))
    v2_all_eq = bool(np.array_equal(preds[('V2', 'A_S19rule')], preds[('V2', 'B_F19rule')]))
    print(f"\nAll 372 V1 predictions identical between sentinel rules: {v1_all_eq}")
    print(f"All 372 V2 predictions identical between sentinel rules: {v2_all_eq}")
    print(f"Any of the 5 affected subjects flipped: {any_flip}")
    f1_v1a = f1_score(y_test, preds[('V1', 'A_S19rule')], average='macro')
    f1_v1b = f1_score(y_test, preds[('V1', 'B_F19rule')], average='macro')
    f1_v2a = f1_score(y_test, preds[('V2', 'A_S19rule')], average='macro')
    f1_v2b = f1_score(y_test, preds[('V2', 'B_F19rule')], average='macro')
    print(f"macro-F1 V1: A={f1_v1a!r} B={f1_v1b!r} delta={f1_v1b - f1_v1a!r}")
    print(f"macro-F1 V2: A={f1_v2a!r} B={f1_v2b!r} delta={f1_v2b - f1_v2a!r}")
    print("\nITEM 3 RESULT: 'delta 0.0' is per-prediction identity, not offsetting flips."
          if (v1_all_eq and v2_all_eq) else
          "\nITEM 3 RESULT: WARNING — prediction vectors differ; see table above.")


def item4_disjointness(f19_labels, s19_labels):
    print("\n" + BAR)
    print("ITEM 4 — SUBJECTID SET-OVERLAP COMPUTATION (live)")
    print(BAR)
    f19_ids = set(f19_labels["SubjectID"])
    s19_ids = set(s19_labels["SubjectID"])
    overlap = f19_ids & s19_ids
    print(f"len(f19_ids) = {len(f19_ids)}")
    print(f"len(s19_ids) = {len(s19_ids)}")
    print(f"len(f19_ids & s19_ids) = {len(overlap)}")
    print(f"overlapping IDs: {sorted(overlap) if overlap else '(none)'}")


def item5_hash_manifest():
    print("\n" + BAR)
    print("ITEM 5 — SHA256 MANIFEST (stored block + live recomputation)")
    print(BAR)
    print("Note: the manifest is embedded as key 'repro_addendum_2026-07-15' inside "
          "4 metrics JSONs; there is no standalone manifest file.")
    with open("results/metrics/outcome_baseline.json") as f:
        stored = json.load(f)["repro_addendum_2026-07-15"]
    print("\nStored block (outcome_baseline.json):")
    print(json.dumps(stored, indent=2))
    print("\nLive recomputation of the same hashes:")
    all_match = True
    for path, stored_hash in stored["input_files_sha256"].items():
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            h.update(fh.read())
        live = h.hexdigest()
        match = live == stored_hash
        all_match &= match
        print(f"  {path}\n    live:   {live}\n    stored: {stored_hash}\n    match: {match}")
    print(f"\nITEM 5 RESULT: all live hashes match stored manifest: {all_match}")
    assert all_match


if __name__ == "__main__":
    f19, s19, f19_labels, s19_labels, label_map, strategy_b = load_all()
    item1_permuted_label_test(f19, s19, label_map, strategy_b)
    item3_per_subject_sentinel(f19, s19, f19_labels, s19_labels, label_map, strategy_b)
    item4_disjointness(f19_labels, s19_labels)
    item5_hash_manifest()
    print("\n" + BAR)
    print("EVIDENCE PASS COMPLETE — nothing written to results/ or data/.")
    print(BAR)
