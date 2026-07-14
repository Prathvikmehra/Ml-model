import argparse
import os
import csv
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42

def naive_line_count(filepath):
    count = 0
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            count += chunk.count(b'\n')
    return count

def csv_line_count(filepath):
    count = 0
    with open(filepath, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            next(reader) # skip header
            for _ in reader:
                count += 1
        except StopIteration:
            pass
    return count

def process_semester(semester_name, data_dir, output_dir, expected_graded):
    os.makedirs(output_dir, exist_ok=True)
    stats = {}
    
    maintable_path = os.path.join(data_dir, "MainTable.csv")
    subject_path = os.path.join(data_dir, "LinkTables", "Subject.csv")
    
    # 1. Row-count sanity
    naive_count = naive_line_count(maintable_path)
    csv_count = csv_line_count(maintable_path)
    df = pd.read_csv(maintable_path)
    pd_count = len(df)
    
    stats["row_count"] = {
        "naive_b_n_count": naive_count,
        "csv_module_count": csv_count,
        "pandas_count": pd_count
    }
    
    # Check mandatory columns
    required_main = ["EventType", "SubjectID", "ProblemID", "AssignmentID", "EventID", "ParentEventID", "ServerTimestamp", "Score"]
    for col in required_main:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in MainTable")
            
    subjects_df = pd.read_csv(subject_path)
    required_subj = ["SubjectID", "X-Grade"]
    for col in required_subj:
        if col not in subjects_df.columns:
            raise ValueError(f"Missing column {col} in Subject.csv")
            
    # Parse timestamp robustly
    df["ServerTimestamp"] = pd.to_datetime(df["ServerTimestamp"], errors='coerce')
    stats["timestamp_nat_count"] = int(df["ServerTimestamp"].isna().sum())
    
    # 2. Grade distribution
    events_subjects = set(df["SubjectID"].dropna().unique())
    grade_subjects = set(subjects_df["SubjectID"].dropna().unique())
    
    subjects_no_events = len(grade_subjects - events_subjects)
    subjects_no_grade = len(events_subjects - grade_subjects)
    graded_subjects_count = len(grade_subjects)
    
    if graded_subjects_count != expected_graded:
        raise ValueError(f"{semester_name}: Graded subject count is {graded_subjects_count}, but expected {expected_graded}.")
        
    stats["grade_sanity"] = {
        "subjects_in_grade_table_no_events": subjects_no_events,
        "subjects_with_events_no_grade": subjects_no_grade,
        "graded_subjects_count": graded_subjects_count
    }
    
    grades = subjects_df["X-Grade"].dropna()
    stats["grade_distribution"] = {
        "mean": float(grades.mean()),
        "median": float(grades.median()),
        "std": float(grades.std()),
        "min": float(grades.min()),
        "max": float(grades.max()),
        "q25": float(grades.quantile(0.25)),
        "q50": float(grades.quantile(0.50)),
        "q75": float(grades.quantile(0.75))
    }
    
    plt.figure()
    plt.hist(grades, bins=20, edgecolor='black')
    plt.title(f"{semester_name} X-Grade Distribution")
    plt.xlabel("X-Grade")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "grade_dist.png"))
    plt.close()
    
    # 3. Event distribution + pairing
    event_counts = df["EventType"].value_counts().to_dict()
    stats["event_counts"] = {str(k): int(v) for k, v in event_counts.items()}
    
    null_parent_counts = df[df["ParentEventID"].isna()]["EventType"].value_counts().to_dict()
    stats["null_parent_event_types"] = {str(k): int(v) for k, v in null_parent_counts.items()}
    
    run_programs = df[df["EventType"] == "Run.Program"]
    run_programs_with_parent = run_programs.dropna(subset=["ParentEventID"])
    
    event_type_map = df.set_index("EventID")["EventType"].to_dict()
    def get_parent_type(pid):
        return event_type_map.get(pid, "Unknown")
        
    parent_types_for_run = run_programs_with_parent["ParentEventID"].map(get_parent_type)
    compile_parents = (parent_types_for_run == "Compile").sum()
    
    fraction_run_paired_compile = compile_parents / len(run_programs) if len(run_programs) > 0 else 0
    
    stats["pairing_analysis"] = {
        "fraction_run_program_with_compile_parent": float(fraction_run_paired_compile),
        "method_used": "Exact ParentEventID to EventID join (no fallback needed if fraction is high)"
    }
    
    has_parent = df.dropna(subset=["ParentEventID"]).copy()
    has_parent["ParentType"] = has_parent["ParentEventID"].map(get_parent_type)
    compile_children = has_parent[has_parent["ParentType"] == "Compile"]
    compile_children_types = compile_children["EventType"].value_counts().to_dict()
    stats["pairing_analysis"]["compile_children_composition"] = {str(k): int(v) for k,v in compile_children_types.items()}
    
    if fraction_run_paired_compile > 0.95:
        stats["pairing_analysis"]["are_paired_by_design"] = "yes"
    else:
        stats["pairing_analysis"]["are_paired_by_design"] = "no"
        
    # 4. Compile/error behavior
    compile_errors = df[df["EventType"] == "Compile.Error"]
    
    ce_per_subject = compile_errors.groupby("SubjectID").size()
    plt.figure()
    plt.hist(ce_per_subject, bins=30, edgecolor='black')
    plt.title(f"{semester_name} Compile.Error per Subject")
    plt.xlabel("Compile.Errors")
    plt.ylabel("Subjects")
    plt.savefig(os.path.join(output_dir, "compile_errors_per_subject.png"))
    plt.close()
    
    ce_per_problem = compile_errors.groupby("ProblemID").size()
    plt.figure()
    plt.hist(ce_per_problem, bins=30, edgecolor='black')
    plt.title(f"{semester_name} Compile.Error per Problem")
    plt.xlabel("Compile.Errors")
    plt.ylabel("Problems")
    plt.savefig(os.path.join(output_dir, "compile_errors_per_problem.png"))
    plt.close()
    
    df_sorted = df.sort_values(["SubjectID", "ProblemID", "ServerTimestamp"]).reset_index(drop=True)
    df_sorted["original_idx"] = df_sorted.index
    
    errors_and_successes = df_sorted[
        (df_sorted["EventType"] == "Compile.Error") | 
        ((df_sorted["EventType"] == "Run.Program") & (df_sorted["Score"] == 1.0))
    ].copy()
    
    errors_and_successes["next_success_time"] = pd.NaT
    errors_and_successes["next_success_idx"] = np.nan
    
    success_mask = (errors_and_successes["EventType"] == "Run.Program") & (errors_and_successes["Score"] == 1.0)
    # assign values using iloc or direct numpy to avoid dtype issues
    errors_and_successes.loc[success_mask, "next_success_time"] = errors_and_successes.loc[success_mask, "ServerTimestamp"]
    errors_and_successes.loc[success_mask, "next_success_idx"] = errors_and_successes.loc[success_mask, "original_idx"]
    
    grouped = errors_and_successes.groupby(["SubjectID", "ProblemID"])
    errors_and_successes["next_success_time"] = grouped["next_success_time"].bfill()
    errors_and_successes["next_success_idx"] = grouped["next_success_idx"].bfill()
    
    only_errors = errors_and_successes[errors_and_successes["EventType"] == "Compile.Error"].copy()
    only_errors = only_errors.dropna(subset=["next_success_time", "next_success_idx"])
    
    only_errors["time_gap_sec"] = (only_errors["next_success_time"] - only_errors["ServerTimestamp"]).dt.total_seconds()
    only_errors["event_gap"] = only_errors["next_success_idx"] - only_errors["original_idx"]
    
    only_errors = only_errors[only_errors["time_gap_sec"] >= 0]
    time_gaps = only_errors["time_gap_sec"].dropna()
    event_gaps = only_errors["event_gap"].dropna()
    
    plt.figure()
    plt.hist(np.log1p(time_gaps), bins=30, edgecolor='black')
    plt.title(f"{semester_name} Error-Recovery Time Gap (log1p sec)")
    plt.xlabel("log1p(Seconds)")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "error_recovery_time_gap.png"))
    plt.close()
    
    plt.figure()
    plt.hist(np.log1p(event_gaps), bins=30, edgecolor='black')
    plt.title(f"{semester_name} Error-Recovery Event Gap (log1p)")
    plt.xlabel("log1p(Events)")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "error_recovery_event_gap.png"))
    plt.close()
    
    # 5. Score behavior
    scores = run_programs["Score"].dropna()
    unique_scores = scores.nunique()
    stats["score_behavior"] = {
        "n_distinct_scores": int(unique_scores),
        "mean": float(scores.mean()),
        "median": float(scores.median()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max())
    }
    
    plt.figure()
    plt.hist(scores, bins=20, edgecolor='black')
    plt.title(f"{semester_name} Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "score_distribution.png"))
    plt.close()
    
    np.random.seed(SEED)
    subject_problems = run_programs[["SubjectID", "ProblemID"]].drop_duplicates()
    sample_size = min(1000, len(subject_problems))
    sampled_sp = subject_problems.sample(n=sample_size, random_state=SEED)
    
    monotonic_count = 0
    fluctuating_count = 0
    
    for _, row in sampled_sp.iterrows():
        sp_events = run_programs[(run_programs["SubjectID"] == row["SubjectID"]) & (run_programs["ProblemID"] == row["ProblemID"])]
        sp_events = sp_events.sort_values("ServerTimestamp")
        sp_scores = sp_events["Score"].dropna().values
        if len(sp_scores) <= 1:
            monotonic_count += 1
        else:
            if np.all(np.diff(sp_scores) >= 0):
                monotonic_count += 1
            else:
                fluctuating_count += 1
                
    stats["score_trajectory"] = {
        "sample_size": sample_size,
        "monotonic_non_decreasing": monotonic_count,
        "fluctuating": fluctuating_count,
        "monotonic_proportion": monotonic_count / sample_size if sample_size > 0 else 0
    }
    
    # 6. Student activity
    subj_events = df.groupby("SubjectID").size()
    subj_problems = df.groupby("SubjectID")["ProblemID"].nunique()
    subj_assignments = df.groupby("SubjectID")["AssignmentID"].nunique()
    df["Date"] = df["ServerTimestamp"].dt.date
    subj_days = df.groupby("SubjectID")["Date"].nunique()
    
    def get_dist_stats(s):
        return {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
            "q25": float(s.quantile(0.25)),
            "q75": float(s.quantile(0.75))
        }
        
    stats["student_activity"] = {
        "events_per_subject": get_dist_stats(subj_events),
        "problems_per_subject": get_dist_stats(subj_problems),
        "assignments_per_subject": get_dist_stats(subj_assignments),
        "active_days_per_subject": get_dist_stats(subj_days)
    }
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs[0,0].hist(subj_events, bins=30, edgecolor='black'); axs[0,0].set_title("Events/Subject")
    axs[0,1].hist(subj_problems, bins=30, edgecolor='black'); axs[0,1].set_title("Problems/Subject")
    axs[1,0].hist(subj_assignments, bins=30, edgecolor='black'); axs[1,0].set_title("Assignments/Subject")
    axs[1,1].hist(subj_days, bins=30, edgecolor='black'); axs[1,1].set_title("Active Days/Subject")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "student_activity.png"))
    plt.close()
    
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_stats = process_semester("F19", args.f19, "results/eda/f19", 506)
    s19_stats = process_semester("S19", args.s19, "results/eda/s19", 372)
    
    summary = {
        "seed_used": SEED,
        "F19": f19_stats,
        "S19": s19_stats,
        "Comparison": {}
    }
    
    for key in f19_stats:
        summary["Comparison"][key] = {
            "F19": f19_stats[key],
            "S19": s19_stats[key]
        }
        
    os.makedirs("results/eda", exist_ok=True)
    with open("results/eda/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
