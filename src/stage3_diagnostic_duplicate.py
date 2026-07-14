import pandas as pd
import json
import os

def main():
    s19_subject_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\LinkTables\Subject.csv"
    f19_subject_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\F19\LinkTables\Subject.csv"
    s19_main_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\MainTable.csv"
    
    # Load without dedup
    s19_subj = pd.read_csv(s19_subject_path)
    f19_subj = pd.read_csv(f19_subject_path)
    
    # 1. Identify S19 duplicates
    s19_counts = s19_subj["SubjectID"].value_counts()
    s19_dupes = s19_counts[s19_counts > 1].index.tolist()
    
    s19_dupe_rows = []
    conflict_type = "None"
    
    for subj in s19_dupes:
        rows = s19_subj[s19_subj["SubjectID"] == subj]
        s19_dupe_rows.extend(rows.to_dict('records'))
        
        # 2. Check conflict type
        unique_grades = rows["X-Grade"].nunique()
        if len(rows.drop_duplicates()) == 1:
            conflict_type = "Rows fully identical"
        elif unique_grades == 1:
            conflict_type = "Same ID, same X-Grade, differ elsewhere"
        else:
            conflict_type = "Same ID, different X-Grade"
            
    # 3. Identify F19 duplicates
    f19_counts = f19_subj["SubjectID"].value_counts()
    f19_dupes = f19_counts[f19_counts > 1].index.tolist()
    
    # 4. Events for duplicated S19 SubjectID
    s19_main = pd.read_csv(s19_main_path, usecols=["SubjectID", "EventID"])
    s19_dupe_event_counts = {}
    for subj in s19_dupes:
        count = len(s19_main[s19_main["SubjectID"] == subj])
        s19_dupe_event_counts[subj] = count
        
    # 5. Reconcile counts
    s19_total_rows = len(s19_subj)
    s19_unique_subjects = s19_subj["SubjectID"].nunique()
    s19_non_null_unique = s19_subj.dropna(subset=["X-Grade"])["SubjectID"].nunique()
    
    report = {
        "S19_duplicate_subject_ids": s19_dupes,
        "S19_duplicate_rows": s19_dupe_rows,
        "S19_conflict_type": conflict_type,
        "F19_duplicate_subject_ids": f19_dupes,
        "S19_events_for_duplicates": s19_dupe_event_counts,
        "reconciliation": {
            "S19_total_rows_in_subject_table": s19_total_rows,
            "S19_unique_subject_ids": s19_unique_subjects,
            "S19_unique_subject_ids_with_grades": s19_non_null_unique,
            "explanation": f"Stage 1/2 reported {s19_non_null_unique} graded subjects because they used distinct-ID counts (set logic). The file has {s19_total_rows} total rows."
        }
    }
    
    out_dir = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\results\labels"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "duplicate_subject_report.json"), "w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
