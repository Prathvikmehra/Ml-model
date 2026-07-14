import pandas as pd
import json
import os
import shutil
import numpy as np

def check_blast_radius(main_path):
    df = pd.read_csv(main_path)
    runs = df[df["EventType"] == "Run.Program"].copy()
    runs["ServerTimestamp_dt"] = pd.to_datetime(runs["ServerTimestamp"])
    
    seq_groups = runs.groupby(["SubjectID", "ProblemID"])
    total_seqs = len(seq_groups)
    
    diff_count = 0
    diff_subjects = set()
    neg_time_count = 0
    
    for name, g in seq_groups:
        g_ts = g.sort_values("ServerTimestamp_dt")
        g_order = g.sort_values("Order")
        
        if g_ts["EventID"].tolist() != g_order["EventID"].tolist():
            diff_count += 1
            diff_subjects.add(name[0])
            
        diffs = g_order["ServerTimestamp_dt"].diff()
        if (diffs.dt.total_seconds() < 0).any():
            neg_time_count += 1
            
    prob_to_asgn = df.dropna(subset=['ProblemID']).groupby("ProblemID")["AssignmentID"].nunique()
    multi_asgn_probs = prob_to_asgn[prob_to_asgn > 1].index.tolist()
    
    return {
        "sequences_differ": diff_count,
        "sequences_differ_pct": (diff_count / total_seqs) * 100 if total_seqs else 0,
        "subjects_with_differ": len(diff_subjects),
        "order_sorted_neg_time_steps": neg_time_count,
        "multi_assignment_problems": multi_asgn_probs
    }

def sentinel_check(s19_features_unimputed, s19_features_imputed):
    unimputed = pd.read_csv(s19_features_unimputed)
    imputed = pd.read_csv(s19_features_imputed)
    
    merged = pd.merge(unimputed, imputed, on="SubjectID", suffixes=('_old', '_new'))
    sentinel_mask = merged['debug_mean_recovery_seconds_old'].isna() & merged['debug_mean_recovery_seconds_new'].notna()
    sentinel_subjects = merged[sentinel_mask]
    
    zero_error_count = (sentinel_subjects['debug_total_compile_errors_old'] == 0).sum()
    all_greater_than_zero = (sentinel_subjects['debug_total_compile_errors_old'] > 0).all()
    
    return {
        "sentinel_subjects_count": len(sentinel_subjects),
        "zero_error_count": int(zero_error_count),
        "all_greater_than_zero": bool(all_greater_than_zero)
    }
    
def diff_csvs(old_path, new_path):
    old_df = pd.read_csv(old_path)
    new_df = pd.read_csv(new_path)
    
    if len(old_df) != len(new_df):
        return {"error": f"Row count changed: {len(old_df)} -> {len(new_df)}"}
        
    diff_res = {}
    
    old_df = old_df.set_index("SubjectID")
    new_df = new_df.set_index("SubjectID")
    
    for col in new_df.columns:
        if col not in old_df.columns:
            continue
            
        old_col = pd.to_numeric(old_df[col], errors='coerce')
        new_col = pd.to_numeric(new_df[col], errors='coerce')
        
        mask = (~np.isclose(old_col.fillna(-9999), new_col.fillna(-9999)))
        changed = mask.sum()
        
        if changed > 0:
            diff_vals = np.abs(new_col[mask] - old_col[mask])
            diff_res[col] = {
                "changed_cells": int(changed),
                "max_abs_delta": float(diff_vals.max()) if len(diff_vals) > 0 else None
            }
            
    return diff_res

def main():
    print("Running Part 1 & 2")
    f19_res = check_blast_radius(r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\F19\MainTable.csv")
    s19_res = check_blast_radius(r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\MainTable.csv")
    
    if len(f19_res["multi_assignment_problems"]) > 0 or len(s19_res["multi_assignment_problems"]) > 0:
        print("STOP: ProblemID spans multiple AssignmentIDs.")
        return
        
    os.makedirs("results/features", exist_ok=True)
    with open("results/features/ordering_blast_radius.json", "w") as f:
        json.dump({"F19": f19_res, "S19": s19_res}, f, indent=2)
        
    print("Running Part 5")
    sentinel_res = sentinel_check("data/processed/s19_features.csv", "data/processed/s19_features_imputed.csv")
    with open("results/features/sentinel_check.json", "w") as f:
        json.dump(sentinel_res, f, indent=2)
        
    if sentinel_res["zero_error_count"] > 0:
        print("STOP: Sentinel check failed!")
        return
        
    print("Running Part 4")
    shutil.copy("data/processed/f19_features.csv", "data/processed/f19_features_OLD.csv")
    shutil.copy("data/processed/s19_features.csv", "data/processed/s19_features_OLD.csv")
    
    os.system(r".venv\Scripts\python.exe src\stage4_features.py --f19 data/raw/F19 --s19 data/raw/S19")
    
    f19_diff = diff_csvs("data/processed/f19_features_OLD.csv", "data/processed/f19_features.csv")
    s19_diff = diff_csvs("data/processed/s19_features_OLD.csv", "data/processed/s19_features.csv")
    
    with open("results/features/stage4_rerun_diff.json", "w") as f:
        json.dump({"F19": f19_diff, "S19": s19_diff}, f, indent=2)
        
if __name__ == "__main__":
    main()
