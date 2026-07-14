import pandas as pd
import json

def check_maintable(main_path):
    df = pd.read_csv(main_path)
    
    cols = df.columns.tolist()
    
    order_exists = "Order" in cols
    eventid_exists = "EventID" in cols
    client_ts_exists = "ClientTimestamp" in cols
    
    order_violations_count = 0
    if order_exists:
        grp = df.dropna(subset=['AssignmentID', 'ProblemID']).groupby(['SubjectID', 'AssignmentID', 'ProblemID'])['Order']
        
        for name, g in grp:
            # Check if Order is strictly increasing as it appears in the file
            if not (g.is_monotonic_increasing and g.duplicated().sum() == 0):
                order_violations_count += 1
                
    eventid_unique = False
    monotonic_violations = 0
    if eventid_exists:
        eventid_unique = df["EventID"].is_unique
        
        df["ServerTimestamp_dt"] = pd.to_datetime(df["ServerTimestamp"])
        df_sorted_by_eid = df.sort_values("EventID")
        diffs = df_sorted_by_eid["ServerTimestamp_dt"].diff()
        monotonic_violations = int((diffs.dt.total_seconds() < 0).sum())
        
    runs = df[df["EventType"] == "Run.Program"].copy()
    runs["ServerTimestamp_dt"] = pd.to_datetime(runs["ServerTimestamp"])
    
    seq_groups = runs.groupby(["SubjectID", "ProblemID"])
    total_seqs = len(seq_groups)
    
    affected_seqs = 0
    affected_samples = []
    
    for name, g in seq_groups:
        if g["ServerTimestamp_dt"].duplicated().any():
            affected_seqs += 1
            if len(affected_samples) < 3:
                # pandas default sort is stable, but can vary.
                # Let's compare sorting by TS vs sorting by TS + EventID/Order
                g_sorted_ts = g.sort_values("ServerTimestamp_dt")
                
                sort_keys = ["ServerTimestamp_dt"]
                if order_exists:
                    sort_keys.append("Order")
                elif eventid_exists:
                    sort_keys.append("EventID")
                    
                g_sorted_ts_and_id = g.sort_values(sort_keys)
                
                ts_order = g_sorted_ts["EventID"].tolist() if eventid_exists else g_sorted_ts.index.tolist()
                id_order = g_sorted_ts_and_id["EventID"].tolist() if eventid_exists else g_sorted_ts_and_id.index.tolist()
                
                affected_samples.append({
                    "SubjectID_ProblemID": [str(name[0]), float(name[1])],
                    "sort_by_TS": ts_order,
                    "sort_by_TS_and_ID": id_order,
                    "differ": ts_order != id_order
                })
                
    return {
        "columns": cols,
        "Order_exists": order_exists,
        "Order_non_strict_groups": order_violations_count if order_exists else None,
        "EventID_exists": eventid_exists,
        "EventID_is_unique": eventid_unique,
        "ClientTimestamp_exists": client_ts_exists,
        "EventID_timestamp_monotonic_violations": monotonic_violations,
        "total_run_sequences": total_seqs,
        "affected_sequences_count": affected_seqs,
        "affected_sequences_pct": (affected_seqs / total_seqs) * 100 if total_seqs > 0 else 0,
        "affected_samples": affected_samples
    }

def main():
    f19_res = check_maintable(r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\F19\MainTable.csv")
    s19_res = check_maintable(r"C:\Users\PRATHVIK\OneDrive\Desktop\reactjs\Ml-model\data\raw\S19\MainTable.csv")
    
    with open("results/stage4_pre_audit.json", "w") as f:
        json.dump({"F19": f19_res, "S19": s19_res}, f, indent=2)
        
if __name__ == "__main__":
    main()
