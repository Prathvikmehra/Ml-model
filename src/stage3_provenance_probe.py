import argparse
import os
import csv
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

SEED = 42

def run_test_a(semester_name, df_main, df_subject):
    run_progs = df_main[df_main["EventType"] == "Run.Program"].copy()
    run_progs["Score"] = pd.to_numeric(run_progs["Score"], errors='coerce')
    run_progs = run_progs.dropna(subset=["Score"])
    
    max_scores = run_progs.groupby(["SubjectID", "ProblemID"])["Score"].max().reset_index()
    proxy_scores = max_scores.groupby("SubjectID")["Score"].mean().reset_index()
    proxy_scores.rename(columns={"Score": "proxy"}, inplace=True)
    
    merged = pd.merge(proxy_scores, df_subject, on="SubjectID", how="inner")
    merged = merged.dropna(subset=["proxy", "X-Grade"])
    
    if len(merged) == 0:
        return {"error": "No overlapping subjects with valid scores"}
        
    X = merged["proxy"]
    y = merged["X-Grade"]
    
    X_sm = sm.add_constant(X)
    model = sm.OLS(y, X_sm).fit()
    
    pearson_r, _ = stats.pearsonr(X, y)
    
    intercept = model.params.get("const", 0.0)
    slope = model.params.get("proxy", 0.0)
    
    return {
        "pearson_r": float(pearson_r),
        "r2": float(model.rsquared),
        "slope": float(slope),
        "intercept": float(intercept)
    }

def print_head(path, name):
    try:
        df = pd.read_csv(path, nrows=3)
        cols = list(df.columns)
        records = df.to_dict('records')
        print(f"--- {name} schema ---")
        print("Columns:", cols)
        for i, r in enumerate(records):
            print(f"Row {i+1}:", r)
        print("-" * 40)
        return cols, df
    except Exception as e:
        print(f"Failed to read {name}: {e}")
        return [], pd.DataFrame()

def run_test_b(early_path, late_path, f19_subj, s19_subj):
    f19_cols, f19_early = print_head(early_path, "F19 early.csv")
    s19_cols, s19_late = print_head(late_path, "S19 late.csv")
    
    res = {}
    
    def process_early_late(path, df_subj, name):
        try:
            df = pd.read_csv(path)
            
            subj_col = None
            for c in ["SubjectID", "subject_id", "Subject", "subject"]:
                if c in df.columns:
                    subj_col = c
                    break
            
            correct_col = None
            for c in ["Correct", "Score", "correct", "score", "Correctness", "CorrectEventually", "Label"]:
                if c in df.columns:
                    correct_col = c
                    break
            
            if not subj_col or not correct_col:
                return {"status": "skipped", "reason": f"Schema doesn't have obvious subject or correctness columns in {name}"}
                
            df[correct_col] = pd.to_numeric(df[correct_col], errors='coerce')
            df = df.dropna(subset=[correct_col])
            
            subject_frac = df.groupby(subj_col)[correct_col].mean().reset_index()
            subject_frac.rename(columns={subj_col: "SubjectID", correct_col: "frac_correct"}, inplace=True)
            
            merged = pd.merge(subject_frac, df_subj, on="SubjectID", how="inner")
            if len(merged) < 2:
                return {"status": "skipped", "reason": "Not enough subjects to correlate"}
            
            X = merged["frac_correct"]
            y = merged["X-Grade"]
            
            pearson_r, _ = stats.pearsonr(X, y)
            X_sm = sm.add_constant(X)
            model = sm.OLS(y, X_sm).fit()
            
            return {
                "status": "success",
                "pearson_r": float(pearson_r),
                "slope": float(model.params.get("frac_correct", 0.0)),
                "intercept": float(model.params.get("const", 0.0))
            }
        except Exception as e:
            return {"status": "skipped", "reason": f"Error: {e}"}

    res["F19"] = process_early_late(early_path, f19_subj, "F19 early.csv")
    res["S19"] = process_early_late(late_path, s19_subj, "S19 late.csv")
    
    return res

def run_test_c(f19_subj, s19_subj, out_dir):
    f19_y = f19_subj["X-Grade"].dropna() / 100.0
    s19_y = s19_subj["X-Grade"].dropna()
    
    quantiles = np.linspace(0, 1, 11)
    f19_q = f19_y.quantile(quantiles)
    s19_q = s19_y.quantile(quantiles)
    
    percentiles = np.linspace(0, 100, 100)
    f19_p = np.percentile(f19_y, percentiles)
    s19_p = np.percentile(s19_y, percentiles)
    
    plt.figure()
    plt.scatter(s19_p, f19_p, alpha=0.7)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel("S19 X-Grade Quantiles")
    plt.ylabel("F19 X-Grade / 100 Quantiles")
    plt.title("Q-Q Plot: F19/100 vs S19")
    plt.savefig(os.path.join(out_dir, "xgrade_qq_f19div100_vs_s19.png"))
    plt.close()
    
    return {
        "F19_skewness": float(f19_y.skew()),
        "S19_skewness": float(s19_y.skew()),
        "quantile_table": {
            str(q): {"F19_div_100": float(f19_q[q]), "S19": float(s19_q[q])}
            for q in quantiles
        }
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", required=True)
    parser.add_argument("--s19", required=True)
    args = parser.parse_args()
    
    f19_main = pd.read_csv(os.path.join(args.f19, "MainTable.csv"))
    f19_subj = pd.read_csv(os.path.join(args.f19, "LinkTables", "Subject.csv"))
    
    s19_main = pd.read_csv(os.path.join(args.s19, "MainTable.csv"))
    s19_subj = pd.read_csv(os.path.join(args.s19, "LinkTables", "Subject.csv"))
    
    out_dir = "results/labels"
    os.makedirs(out_dir, exist_ok=True)
    
    summary = {}
    
    res_a_f19 = run_test_a("F19", f19_main, f19_subj)
    res_a_s19 = run_test_a("S19", s19_main, s19_subj)
    
    slope_ratio = None
    if "slope" in res_a_f19 and "slope" in res_a_s19 and res_a_s19["slope"] != 0:
        slope_ratio = res_a_f19["slope"] / res_a_s19["slope"]
        
    summary["Test_A"] = {
        "F19": res_a_f19,
        "S19": res_a_s19,
        "slope_ratio_F19_to_S19": slope_ratio
    }
    
    early_path = os.path.join(args.f19, "early.csv")
    late_path = os.path.join(args.s19, "late.csv")
    summary["Test_B"] = run_test_b(early_path, late_path, f19_subj, s19_subj)
    
    summary["Test_C"] = run_test_c(f19_subj, s19_subj, out_dir)
    
    summary["evidence_summary"] = (
        f"Test A shows R^2 of {res_a_f19.get('r2', 'N/A'):.4f} for F19 and {res_a_s19.get('r2', 'N/A'):.4f} for S19. "
        f"The slope ratio (F19/S19) is {slope_ratio:.4f}. "
        f"Test B status: F19 {summary['Test_B']['F19']['status']}, S19 {summary['Test_B']['S19']['status']}. "
        f"Test C shows skewness of {summary['Test_C']['F19_skewness']:.4f} (F19/100) and {summary['Test_C']['S19_skewness']:.4f} (S19)."
    )
    
    with open(os.path.join(out_dir, "provenance_probe.json"), "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
