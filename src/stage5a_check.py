import argparse
import os
import json
import pandas as pd
import numpy as np

def diagnose_nans(feat_df):
    nan_rows = feat_df[feat_df.isna().any(axis=1)]
    diagnosis = []
    
    for _, row in nan_rows.iterrows():
        subj = row["SubjectID"]
        
        recov_cols = ["debug_mean_recovery_attempts", "debug_mean_recovery_seconds"]
        for col in recov_cols:
            if pd.isna(row[col]):
                if row["debug_total_compile_errors"] == 0:
                    cause = "never_errored"
                else:
                    cause = "errored_but_never_recovered"
                diagnosis.append({"SubjectID": subj, "feature": col, "cause": cause})
                
        solv_cols = ["eff_mean_attempts_to_first_success", "eff_compile_errors_per_solved"]
        for col in solv_cols:
            if pd.isna(row[col]):
                if row["persist_abandoned_frac"] == 1.0 or pd.isna(row["eff_mean_attempts_to_first_success"]):
                    cause = "never_solved_any"
                else:
                    cause = "other"
                diagnosis.append({"SubjectID": subj, "feature": col, "cause": cause})
                
    return diagnosis

def impute_features(f19_feat, s19_feat, diagnoses):
    f19_imputed = f19_feat.copy()
    s19_imputed = s19_feat.copy()
    
    sentinels = {"F19": {}, "S19": {}}
    
    EXPECTED_SENTINEL_COLS = {
        "debug_mean_recovery_attempts", "debug_mean_recovery_seconds",
        "eff_mean_attempts_to_first_success", "eff_compile_errors_per_solved",
    }
    for sem_name, df, df_imp in [("F19", f19_feat, f19_imputed), ("S19", s19_feat, s19_imputed)]:
        affected_cols = df.columns[df.isna().any()].tolist()
        unexpected = set(affected_cols) - EXPECTED_SENTINEL_COLS
        if unexpected:
            raise ValueError(f"{sem_name}: unexpected NaN columns outside sentinel whitelist: {sorted(unexpected)}")
        for col in affected_cols:
            max_val = df[col].max()
            sentinel = 1.5 * max_val
            sentinels[sem_name][col] = float(sentinel)
            df_imp[col] = df_imp[col].fillna(sentinel)
            
    for df_imp in [f19_imputed, s19_imputed]:
        df_imp["solved_any"] = (df_imp["persist_abandoned_frac"] < 1.0).astype(int)
        
    add_had_error = False
    for d in diagnoses:
        if d["cause"] == "errored_but_never_recovered":
            subj = d["SubjectID"]
            if subj in s19_imputed["SubjectID"].values:
                if s19_imputed.loc[s19_imputed["SubjectID"] == subj, "solved_any"].values[0] == 1:
                    add_had_error = True
            elif subj in f19_imputed["SubjectID"].values:
                if f19_imputed.loc[f19_imputed["SubjectID"] == subj, "solved_any"].values[0] == 1:
                    add_had_error = True
                    
    if add_had_error:
        for df_imp in [f19_imputed, s19_imputed]:
            df_imp["had_any_error"] = (df_imp["debug_total_compile_errors"] > 0).astype(int)
            
    return f19_imputed, s19_imputed, sentinels

def check_time_artifacts(f19_main_path, s19_main_path, out_dir):
    f19 = pd.read_csv(f19_main_path)
    s19 = pd.read_csv(s19_main_path)
    
    res = {}
    
    res["ServerTimezone_exists"] = {"F19": "ServerTimezone" in f19.columns, "S19": "ServerTimezone" in s19.columns}
    if "ServerTimezone" in f19.columns:
        res["F19_timezones"] = f19["ServerTimezone"].dropna().unique().tolist()
    if "ServerTimezone" in s19.columns:
        res["S19_timezones"] = s19["ServerTimezone"].dropna().unique().tolist()
        
    f19["ServerTimestamp"] = pd.to_datetime(f19["ServerTimestamp"])
    s19["ServerTimestamp"] = pd.to_datetime(s19["ServerTimestamp"])
    
    f19_ms = f19["ServerTimestamp"].dt.microsecond
    s19_ms = s19["ServerTimestamp"].dt.microsecond
    
    res["precision"] = {
        "F19_has_milliseconds": bool((f19_ms > 0).any()),
        "S19_has_milliseconds": bool((s19_ms > 0).any())
    }
    
    gap_stats = {}
    
    for sem_name, df in [("F19", f19), ("S19", s19)]:
        df = df.sort_values(["SubjectID", "ProblemID", "ServerTimestamp"])
        df["prev_time"] = df.groupby(["SubjectID", "ProblemID"])["ServerTimestamp"].shift(1)
        df["gap_sec"] = (df["ServerTimestamp"] - df["prev_time"]).dt.total_seconds()
        
        gaps = df["gap_sec"].dropna()
        
        median_gap = gaps.median()
        p95_gap = gaps.quantile(0.95)
        
        samples = []
        sampled_groups = df[["SubjectID", "ProblemID"]].drop_duplicates().head(5)
        for _, row in sampled_groups.iterrows():
            subj, prob = row["SubjectID"], row["ProblemID"]
            seq = df[(df["SubjectID"] == subj) & (df["ProblemID"] == prob)]["gap_sec"].dropna().tolist()
            samples.append({"SubjectID": subj, "ProblemID": prob, "gaps": seq})
            
        gap_stats[sem_name] = {
            "median_gap": float(median_gap),
            "p95_gap": float(p95_gap),
            "ratio_p95_to_median": float(p95_gap / median_gap) if median_gap > 0 else 0.0,
            "samples": samples
        }
        
    res["gaps"] = gap_stats
    
    with open(os.path.join(out_dir, "time_artifact_check.json"), "w") as f:
        json.dump(res, f, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_feat = pd.read_csv("data/processed/f19_features.csv")
    s19_feat = pd.read_csv("data/processed/s19_features.csv")
    
    f19_diag = diagnose_nans(f19_feat)
    s19_diag = diagnose_nans(s19_feat)
    
    all_diag = f19_diag + s19_diag
    
    counts = {"F19": {}, "S19": {}}
    for d in f19_diag:
        c = d["cause"]
        counts["F19"][c] = counts["F19"].get(c, 0) + 1
    for d in s19_diag:
        c = d["cause"]
        counts["S19"][c] = counts["S19"].get(c, 0) + 1
        
    res_dir = "results/features"
    os.makedirs(res_dir, exist_ok=True)
    
    with open(os.path.join(res_dir, "nan_root_cause.json"), "w") as f:
        json.dump({"counts": counts, "details": all_diag}, f, indent=2)
        
    any_never_errored = any(d["cause"] == "never_errored" for d in all_diag)
    
    if any_never_errored:
        print("STOP: never_errored NaN found. Not proceeding with imputation.")
    else:
        f19_imp, s19_imp, sentinels = impute_features(f19_feat, s19_feat, all_diag)
        f19_imp.to_csv("data/processed/f19_features_imputed.csv", index=False)
        s19_imp.to_csv("data/processed/s19_features_imputed.csv", index=False)
        
        with open(os.path.join(res_dir, "sentinels.json"), "w") as f:
            json.dump(sentinels, f, indent=2)
            
    check_time_artifacts(os.path.join(args.f19, "MainTable.csv"), os.path.join(args.s19, "MainTable.csv"), res_dir)
    
if __name__ == "__main__":
    main()
