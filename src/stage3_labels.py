import argparse
import os
import csv
import json
import pandas as pd
import numpy as np

SEED = 42

def process_semester(semester, main_path, subject_path, expected_n, out_csv_path):
    main_df = pd.read_csv(main_path)
    subject_df = pd.read_csv(subject_path)
    
    events_subjects = set(main_df["SubjectID"].dropna().unique())
    grade_subjects = set(subject_df["SubjectID"].dropna().unique())
    
    # Dedup
    if semester == "S19":
        subject_df = subject_df.drop_duplicates()
        
    valid_subjects = events_subjects.intersection(set(subject_df["SubjectID"].dropna().unique()))
    
    subjects_no_events = len(set(subject_df["SubjectID"].dropna().unique()) - events_subjects)
    subjects_no_grade = len(events_subjects - set(subject_df["SubjectID"].dropna().unique()))
    
    # Exclude ungraded subjects
    label_df = subject_df[subject_df["SubjectID"].isin(valid_subjects)].copy()
    label_df = label_df.dropna(subset=["X-Grade"])
    
    final_n = len(label_df)
    
    if final_n != expected_n:
        raise ValueError(f"{semester}: Final N is {final_n}, but expected {expected_n}")
        
    # Tertiles
    q33 = label_df["X-Grade"].quantile(1/3.0)
    q67 = label_df["X-Grade"].quantile(2/3.0)
    
    def get_class(x):
        if pd.isna(x):
            return np.nan
        if x <= q33:
            return "Low"
        elif x <= q67:
            return "Medium"
        else:
            return "High"
            
    label_df["competency_class"] = label_df["X-Grade"].apply(get_class)
    
    class_counts = label_df["competency_class"].value_counts().to_dict()
    class_props = label_df["competency_class"].value_counts(normalize=True).to_dict()
    
    out_df = pd.DataFrame({
        "SubjectID": label_df["SubjectID"],
        "competency_class": label_df["competency_class"],
        "X-Grade": label_df["X-Grade"]
    })
    
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    out_df.to_csv(out_csv_path, index=False)
    
    flags = []
    for c, p in class_props.items():
        if p < 0.15:
            flags.append(f"{c} is under 15% ({p*100:.1f}%)")
            
    summary = {
        "thresholds": {"q33": float(q33), "q67": float(q67)},
        "class_counts": {k: int(v) for k,v in class_counts.items()},
        "class_proportions": {k: float(v) for k,v in class_props.items()},
        "exclusion_counts": {
            "events_but_no_grade": subjects_no_grade,
            "grade_but_no_events": subjects_no_events
        },
        "final_n": final_n,
        "flags": flags
    }
    
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_main = os.path.join(args.f19, "MainTable.csv")
    f19_subj = os.path.join(args.f19, "LinkTables", "Subject.csv")
    s19_main = os.path.join(args.s19, "MainTable.csv")
    s19_subj = os.path.join(args.s19, "LinkTables", "Subject.csv")
    
    f19_csv = "data/processed/f19_labels.csv"
    s19_csv = "data/processed/s19_labels.csv"
    
    f19_sum = process_semester("F19", f19_main, f19_subj, 506, f19_csv)
    s19_sum = process_semester("S19", s19_main, s19_subj, 372, s19_csv)
    
    out_dir = "results/labels"
    os.makedirs(out_dir, exist_ok=True)
    
    summary_full = {
        "F19": f19_sum,
        "S19": s19_sum,
        "Comparison": {
            "thresholds": {
                "F19": f19_sum["thresholds"],
                "S19": s19_sum["thresholds"]
            },
            "class_proportions": {
                "F19": f19_sum["class_proportions"],
                "S19": s19_sum["class_proportions"]
            }
        }
    }
    
    with open(os.path.join(out_dir, "label_summary.json"), "w") as f:
        json.dump(summary_full, f, indent=2)

if __name__ == "__main__":
    main()
