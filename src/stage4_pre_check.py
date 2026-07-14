import argparse
import os
import json
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_main = pd.read_csv(os.path.join(args.f19, "MainTable.csv"))
    s19_main = pd.read_csv(os.path.join(args.s19, "MainTable.csv"))
    
    f19_main = f19_main.dropna(subset=["AssignmentID", "ProblemID"]).copy()
    s19_main = s19_main.dropna(subset=["AssignmentID", "ProblemID"]).copy()
    
    f19_assign = set(f19_main["AssignmentID"].unique())
    s19_assign = set(s19_main["AssignmentID"].unique())
    
    f19_only_assign = f19_assign - s19_assign
    
    f19_only_assign_stats = {}
    if len(f19_only_assign) > 0:
        for aid in f19_only_assign:
            mask = f19_main["AssignmentID"] == aid
            subj_count = f19_main[mask]["SubjectID"].nunique()
            total_subj = f19_main["SubjectID"].nunique()
            events = len(f19_main[mask])
            total_events = len(f19_main)
            f19_only_assign_stats[float(aid)] = {
                "subjects": subj_count,
                "fraction_subjects": subj_count / total_subj,
                "events": events,
                "fraction_events": events / total_events
            }
            
    f19_problems = set(f19_main["ProblemID"].unique())
    s19_problems = set(s19_main["ProblemID"].unique())
    f19_only_problems = f19_problems - s19_problems
    
    shared_assign = f19_assign.intersection(s19_assign)
    
    diagnostic = {}
    for aid in shared_assign:
        f19_a = f19_main[f19_main["AssignmentID"] == aid]
        s19_a = s19_main[s19_main["AssignmentID"] == aid]
        
        f19_eps = f19_a.groupby("SubjectID").size().median()
        s19_eps = s19_a.groupby("SubjectID").size().median()
        
        f19_runs = f19_a[f19_a["EventType"] == "Run.Program"]
        s19_runs = s19_a[s19_a["EventType"] == "Run.Program"]
        
        f19_aps = f19_runs.groupby(["SubjectID", "ProblemID"]).size().median() if not f19_runs.empty else 0
        s19_aps = s19_runs.groupby(["SubjectID", "ProblemID"]).size().median() if not s19_runs.empty else 0
        
        inflation = False
        if (f19_eps > s19_eps * 1.5) or (f19_aps > s19_aps * 1.5):
            inflation = True
            
        diagnostic[float(aid)] = {
            "F19_median_events_per_subject": float(f19_eps),
            "S19_median_events_per_subject": float(s19_eps),
            "F19_median_attempts_per_subject_problem": float(f19_aps),
            "S19_median_attempts_per_subject_problem": float(s19_aps),
            "inflation_flag": inflation
        }
        
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    
    report = {
        "F19_assignments": sorted([float(x) for x in f19_assign]),
        "S19_assignments": sorted([float(x) for x in s19_assign]),
        "identical_assignments": f19_assign == s19_assign,
        "F19_assignment_count": len(f19_assign),
        "S19_assignment_count": len(s19_assign),
        "F19_only_assignments": [float(x) for x in f19_only_assign],
        "F19_only_assignment_stats": f19_only_assign_stats,
        "F19_only_problems": [float(x) for x in f19_only_problems],
        "folded_events_diagnostic": diagnostic
    }
    
    with open(os.path.join(out_dir, "assignment_alignment_check.json"), "w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
