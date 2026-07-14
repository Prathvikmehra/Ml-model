import pandas as pd
import json
import os

def main():
    f19_main_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\F19\MainTable.csv"
    f19_subj_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\F19\LinkTables\Subject.csv"
    
    s19_main_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\MainTable.csv"
    s19_subj_path = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\LinkTables\Subject.csv"
    
    # Step 0
    s19_subj = pd.read_csv(s19_subj_path)
    s19_subj_dedup = s19_subj.drop_duplicates() # full row drop_duplicates
    s19_graded = s19_subj_dedup.dropna(subset=["X-Grade"])
    
    f19_subj = pd.read_csv(f19_subj_path)
    f19_graded = f19_subj.dropna(subset=["X-Grade"])
    
    s19_count = len(s19_graded)
    f19_count = len(f19_graded)
    
    if s19_count != 372:
        raise ValueError(f"S19 graded subjects count is {s19_count}, expected 372")
        
    # Step 1
    def get_compile_parents(main_path):
        main_df = pd.read_csv(main_path, usecols=["EventID", "ParentEventID", "EventType"])
        event_type_map = main_df.set_index("EventID")["EventType"].to_dict()
        compiles = main_df[main_df["EventType"] == "Compile"].dropna(subset=["ParentEventID"])
        parent_types = compiles["ParentEventID"].map(lambda pid: event_type_map.get(pid, "Unknown"))
        return parent_types.value_counts().to_dict()
        
    f19_parents = get_compile_parents(f19_main_path)
    s19_parents = get_compile_parents(s19_main_path)
    
    # Step 2
    provenance = "UNCONFIRMED: DatasetMetadata.csv contains no X-Grade definition and no other in-repo file documents it. F19 is 0-100, S19 is 0-1, distributions consistent with same-measure-different-scale but unverified."
    
    # Step 3
    f19_subj["X_Grade_normalized"] = f19_subj["X-Grade"] / 100.0
    s19_subj_dedup = s19_subj_dedup.copy()
    s19_subj_dedup["X_Grade_normalized"] = s19_subj_dedup["X-Grade"]
    
    res = {
        "s19_post_dedup_count": s19_count,
        "f19_count": f19_count,
        "f19_compile_parents": f19_parents,
        "s19_compile_parents": s19_parents,
        "provenance": provenance,
        "step_3_check": "X_Grade_normalized created in memory successfully without overwriting original X-Grade"
    }
    
    out_dir = r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\results\labels"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "task_a_report.json"), "w") as f:
        json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
