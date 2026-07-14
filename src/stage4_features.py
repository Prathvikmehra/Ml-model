import argparse
import os
import json
import pandas as pd
import numpy as np

SEED = 42

def check_492(f19_main, s19_main, out_dir):
    f19_492 = f19_main[f19_main["AssignmentID"] == 492.0]
    f19_active_492 = f19_492["SubjectID"].nunique()
    f19_total_subj = f19_main["SubjectID"].nunique()
    
    s19_492 = s19_main[s19_main["AssignmentID"] == 492.0]
    
    f19_prob_events = f19_492.groupby("ProblemID").size().to_dict()
    s19_prob_events = s19_492.groupby("ProblemID").size().to_dict()
    
    f19_probs = set(f19_492["ProblemID"].dropna().unique())
    s19_probs = set(s19_492["ProblemID"].dropna().unique())
    
    res = {
        "F19_fraction_active_on_492": f19_active_492 / f19_total_subj if f19_total_subj else 0,
        "F19_active_subjects": f19_active_492,
        "F19_total_subjects": f19_total_subj,
        "492_ProblemIDs_shared": bool(f19_probs.issubset(s19_probs) and s19_probs.issubset(f19_probs)),
        "event_counts_per_problem": {
            "F19": {float(k): int(v) for k,v in f19_prob_events.items()},
            "S19": {float(k): int(v) for k,v in s19_prob_events.items()}
        }
    }
    
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "assignment_492_diagnostic.json"), "w") as f:
        json.dump(res, f, indent=2)

def compute_features(main_df, label_df, semester):
    main_df["ServerTimestamp"] = pd.to_datetime(main_df["ServerTimestamp"])
    
    event_type_map = main_df.set_index("EventID")["EventType"].to_dict()
    
    compiles = main_df[main_df["EventType"] == "Compile"]
    compile_errors = main_df[main_df["EventType"] == "Compile.Error"]
    errored_compile_ids = set(compile_errors["ParentEventID"].dropna())
    
    runs = main_df[main_df["EventType"] == "Run.Program"].copy()
    runs["Score"] = pd.to_numeric(runs["Score"], errors='coerce').fillna(0.0)
    
    run_to_compile = compiles.dropna(subset=["ParentEventID"]).groupby("ParentEventID")["EventID"].apply(list).to_dict()
    
    def has_error(run_id):
        child_compiles = run_to_compile.get(run_id, [])
        for c in child_compiles:
            if c in errored_compile_ids:
                return True
        return False
        
    runs["is_error"] = runs["EventID"].apply(has_error)
    runs = runs.sort_values(["SubjectID", "ProblemID", "Order"])
    
    features = []
    subjects = label_df["SubjectID"].unique()
    
    subj_compile_errors = compile_errors.groupby("SubjectID").size().to_dict()
    subj_total_events = main_df.groupby("SubjectID").size().to_dict()
    
    main_df["Date"] = main_df["ServerTimestamp"].dt.date
    subj_active_days = main_df.groupby("SubjectID")["Date"].nunique().to_dict()
    
    for subj in subjects:
        subj_runs = runs[runs["SubjectID"] == subj].copy()
        
        f_dict = {"SubjectID": subj}
        
        tot_attempts = len(subj_runs)
        tot_compile_errors = subj_compile_errors.get(subj, 0)
        tot_events = subj_total_events.get(subj, 0)
        active_days = subj_active_days.get(subj, 0)
        
        if tot_attempts == 0:
            raise ValueError(f"{semester}: graded subject {subj} has 0 Run.Program attempts; "
                             f"cannot compute behavioral features — investigate before proceeding.")
            
        f_dict["debug_total_compile_errors"] = tot_compile_errors
        f_dict["debug_error_rate"] = tot_compile_errors / tot_attempts
        
        errored_attempts = subj_runs["is_error"].sum()
        f_dict["debug_errored_attempt_frac"] = errored_attempts / tot_attempts
        
        problems = subj_runs["ProblemID"].unique()
        
        recovery_attempts_list = []
        recovery_seconds_list = []
        max_consec_errors_list = []
        
        solved_count = 0
        attempts_to_solve = []
        first_attempt_solve = 0
        score_gains = []
        seconds_per_attempt = []
        seconds_per_problem = []
        monotonic_probs = 0
        within_prob_impr = []
        max_attempts_one_prob = 0
        
        for prob in problems:
            pr = subj_runs[subj_runs["ProblemID"] == prob].copy()
            n_attempts = len(pr)
            if n_attempts > max_attempts_one_prob:
                max_attempts_one_prob = n_attempts
                
            is_err_arr = pr["is_error"].values
            times_arr = pr["ServerTimestamp"].values
            scores_arr = pr["Score"].values
            
            max_consec = 0
            curr_consec = 0
            for e in is_err_arr:
                if e:
                    curr_consec += 1
                    max_consec = max(max_consec, curr_consec)
                else:
                    curr_consec = 0
            max_consec_errors_list.append(max_consec)
            
            for i in range(n_attempts):
                if is_err_arr[i]:
                    for j in range(i+1, n_attempts):
                        if not is_err_arr[j]:
                            recovery_attempts_list.append(j - i)
                            dt = (times_arr[j] - times_arr[i]) / np.timedelta64(1, 's')
                            recovery_seconds_list.append(max(0.0, float(dt)))
                            break
                            
            solved_mask = scores_arr >= 1.0 - 1e-9
            if solved_mask.any():
                solved_count += 1
                first_succ = int(np.argmax(solved_mask)) + 1
                attempts_to_solve.append(first_succ)
                if first_succ == 1:
                    first_attempt_solve += 1
                    
            if n_attempts > 1:
                sg = (scores_arr[-1] - scores_arr[0]) / (n_attempts - 1)
                score_gains.append(sg)
                
            within_prob_impr.append(scores_arr[-1] - scores_arr[0])
            
            if np.all(np.diff(scores_arr) >= 0):
                monotonic_probs += 1
                
            duration = float((np.max(times_arr) - np.min(times_arr)) / np.timedelta64(1, 's'))
            seconds_per_problem.append(duration)
            if n_attempts > 1:
                seconds_per_attempt.append(duration / (n_attempts - 1))
                
        f_dict["debug_mean_recovery_attempts"] = np.mean(recovery_attempts_list) if recovery_attempts_list else np.nan
        f_dict["debug_mean_recovery_seconds"] = np.mean(recovery_seconds_list) if recovery_seconds_list else np.nan
        f_dict["debug_max_consecutive_errors"] = np.max(max_consec_errors_list) if max_consec_errors_list else 0
        
        f_dict["persist_total_attempts"] = tot_attempts
        f_dict["persist_problems_attempted"] = len(problems)
        f_dict["persist_max_attempts_one_problem"] = max_attempts_one_prob
        f_dict["persist_mean_attempts_per_problem"] = tot_attempts / len(problems) if len(problems) > 0 else np.nan
        f_dict["persist_frac_problems_attempted"] = len(problems) / 50.0
        f_dict["persist_abandoned_frac"] = (len(problems) - solved_count) / len(problems) if len(problems) > 0 else np.nan
        
        f_dict["eff_mean_attempts_to_first_success"] = np.mean(attempts_to_solve) if attempts_to_solve else np.nan
        f_dict["eff_first_attempt_success_rate"] = first_attempt_solve / len(problems) if len(problems) > 0 else np.nan
        f_dict["eff_score_gain_per_attempt"] = np.mean(score_gains) if score_gains else np.nan
        
        f_dict["eff_compile_errors_per_solved"] = tot_compile_errors / solved_count if solved_count > 0 else np.nan
        f_dict["eff_mean_seconds_per_attempt"] = np.mean(seconds_per_attempt) if seconds_per_attempt else np.nan
        f_dict["eff_mean_seconds_per_problem"] = np.mean(seconds_per_problem) if seconds_per_problem else np.nan
        
        f_dict["prog_active_days"] = active_days
        f_dict["prog_events_per_active_day"] = tot_events / active_days if active_days > 0 else np.nan
        f_dict["prog_score_monotonic_frac"] = monotonic_probs / len(problems) if len(problems) > 0 else np.nan
        f_dict["prog_mean_within_problem_improvement"] = np.mean(within_prob_impr) if within_prob_impr else np.nan
        
        features.append(f_dict)
        
    feat_df = pd.DataFrame(features)
    final_df = pd.merge(label_df, feat_df, on="SubjectID", how="inner")
    
    return final_df

def create_dictionary(f19_feat, s19_feat, out_dir):
    features_meta = {
        "debug_total_compile_errors": ("Debugging", "raw_count", "Total compile errors across all attempts"),
        "debug_error_rate": ("Debugging", "normalized_ratio", "Compile errors per total attempts"),
        "debug_errored_attempt_frac": ("Debugging", "normalized_ratio", "Fraction of attempts that resulted in a compile error"),
        "debug_mean_recovery_attempts": ("Debugging", "raw_count", "Mean attempts from each errored attempt to the next non-errored attempt on the same problem (each error in a streak counted separately)"),
        "debug_mean_recovery_seconds": ("Debugging", "raw_count", "Mean seconds from each errored attempt to the next non-errored attempt on the same problem (each error in a streak counted separately)"),
        "debug_max_consecutive_errors": ("Debugging", "raw_count", "Longest streak of compile errors on a single problem"),
        
        "persist_total_attempts": ("Persistence", "raw_count", "Total Run.Program attempts"),
        "persist_problems_attempted": ("Persistence", "raw_count", "Number of distinct problems attempted"),
        "persist_max_attempts_one_problem": ("Persistence", "raw_count", "Maximum attempts on any single problem"),
        "persist_mean_attempts_per_problem": ("Persistence", "normalized_ratio", "Mean attempts per problem"),
        "persist_frac_problems_attempted": ("Persistence", "normalized_ratio", "Fraction of the 50 problems attempted"),
        "persist_abandoned_frac": ("Persistence", "normalized_ratio", "Fraction of attempted problems never solved"),
        
        "eff_mean_attempts_to_first_success": ("Efficiency", "raw_count", "Mean attempts until first Score=1.0"),
        "eff_first_attempt_success_rate": ("Efficiency", "normalized_ratio", "Fraction of problems solved on first attempt"),
        "eff_score_gain_per_attempt": ("Efficiency", "normalized_ratio", "Mean score gain per attempt within a problem"),
        "eff_compile_errors_per_solved": ("Efficiency", "normalized_ratio", "Total compile errors divided by problems solved"),
        "eff_mean_seconds_per_attempt": ("Efficiency", "raw_count", "Mean seconds elapsed per attempt"),
        "eff_mean_seconds_per_problem": ("Efficiency", "raw_count", "Mean seconds elapsed per problem"),
        
        "prog_active_days": ("Progression", "raw_count", "Number of unique calendar days with activity"),
        "prog_events_per_active_day": ("Progression", "normalized_ratio", "Total events divided by active days"),
        "prog_score_monotonic_frac": ("Progression", "normalized_ratio", "Fraction of problems with non-decreasing score"),
        "prog_mean_within_problem_improvement": ("Progression", "normalized_ratio", "Mean last_score - first_score per problem")
    }
    
    dict_res = {}
    sum_res = {}
    
    for f, (dim, typ, desc) in features_meta.items():
        f19_col = pd.to_numeric(f19_feat[f], errors='coerce')
        s19_col = pd.to_numeric(s19_feat[f], errors='coerce')
        
        f19_nan = int(f19_col.isna().sum())
        s19_nan = int(s19_col.isna().sum())
        
        f19_min, f19_med, f19_max = f19_col.min(), f19_col.median(), f19_col.max()
        s19_min, s19_med, s19_max = s19_col.min(), s19_col.median(), s19_col.max()
        
        dict_res[f] = {
            "name": f,
            "dimension": dim,
            "type": typ,
            "definition": desc,
            "F19_NaNs": f19_nan,
            "S19_NaNs": s19_nan,
            "F19_stats": {"min": float(f19_min) if pd.notna(f19_min) else None, "median": float(f19_med) if pd.notna(f19_med) else None, "max": float(f19_max) if pd.notna(f19_max) else None},
            "S19_stats": {"min": float(s19_min) if pd.notna(s19_min) else None, "median": float(s19_med) if pd.notna(s19_med) else None, "max": float(s19_max) if pd.notna(s19_max) else None}
        }
        
        sum_res[f] = {
            "F19_median": float(f19_med) if pd.notna(f19_med) else None,
            "S19_median": float(s19_med) if pd.notna(s19_med) else None
        }
        
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "feature_dictionary.json"), "w") as fp:
        json.dump(dict_res, fp, indent=2)
        
    with open(os.path.join(out_dir, "feature_summary.json"), "w") as fp:
        json.dump(sum_res, fp, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_main = pd.read_csv(os.path.join(args.f19, "MainTable.csv"))
    s19_main = pd.read_csv(os.path.join(args.s19, "MainTable.csv"))
    
    # Step 0: 492 characterization
    out_dir = "results/features"
    check_492(f19_main, s19_main, out_dir)
    
    # Step 1-3: Features
    f19_label_path = "data/processed/f19_labels.csv"
    s19_label_path = "data/processed/s19_labels.csv"
    
    f19_labels = pd.read_csv(f19_label_path)
    s19_labels = pd.read_csv(s19_label_path)
    
    f19_feat = compute_features(f19_main, f19_labels, "F19")
    s19_feat = compute_features(s19_main, s19_labels, "S19")
    
    if len(f19_feat) != 506:
        raise ValueError(f"F19 features join count is {len(f19_feat)}, expected 506")
    if len(s19_feat) != 372:
        raise ValueError(f"S19 features join count is {len(s19_feat)}, expected 372")
        
    f19_feat.to_csv("data/processed/f19_features.csv", index=False)
    s19_feat.to_csv("data/processed/s19_features.csv", index=False)
    
    create_dictionary(f19_feat, s19_feat, out_dir)

if __name__ == "__main__":
    main()
