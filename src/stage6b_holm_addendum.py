import json
import numpy as np
import os
import shutil
import pandas as pd
from scipy.stats import wilcoxon

# Re-use logic from stage6b to get exact folds
from stage6b_baselines import compute_outcome_features, get_models, evaluate_models, run_wilcoxon

def run_holm():
    # 1. Backups
    if not os.path.exists("results/metrics/model_freeze_sanity.pre_holm.json"):
        shutil.copy("results/metrics/model_freeze_sanity.json", "results/metrics/model_freeze_sanity.pre_holm.json")
    if not os.path.exists("results/metrics/outcome_baseline.pre_holm.json"):
        shutil.copy("results/metrics/outcome_baseline.json", "results/metrics/outcome_baseline.pre_holm.json")
        
    with open("results/metrics/model_freeze_sanity.json") as f:
        sanity = json.load(f)
    with open("results/metrics/outcome_baseline.json") as f:
        outcome = json.load(f)
    with open("results/metrics/stage6_model_selection.json") as f:
        stage6 = json.load(f)
        
    strategy_b = stage6["feature_list"]
    
    # We must recompute folds for sanity because they aren't stored
    f19_base = pd.read_csv("data/processed/f19_features_imputed.csv")[["SubjectID", "competency_class"] + strategy_b]
    s19_base = pd.read_csv("data/processed/s19_features_imputed.csv")[["SubjectID", "competency_class"] + strategy_b]
    
    f19_main = pd.read_csv("data/raw/F19/MainTable.csv")
    s19_main = pd.read_csv("data/raw/S19/MainTable.csv")
    f19_out, _ = compute_outcome_features(f19_main, "F19")
    s19_out, _ = compute_outcome_features(s19_main, "S19")
    
    f19_merged = pd.merge(f19_base, f19_out, on="SubjectID", how="left")
    s19_merged = pd.merge(s19_base, s19_out, on="SubjectID", how="left")
    
    from statsmodels.stats.multitest import multipletests
    
    # 2. CHECK 1: Outcome Baseline (2 tests per semester: Tier1 vs Stage6 Linear, Tier2 vs Stage6 Linear)
    for sem in ["F19", "S19"]:
        s6_folds = stage6["results"][f"{sem}-clf"]["Linear"]["macro-F1"]["folds"]
        
        p_raws = []
        keys = []
        for tier in ["Tier1", "Tier2"]:
            tier_folds = outcome["results"][sem][tier]["Linear"]["folds"]
            p = run_wilcoxon(s6_folds, tier_folds)
            stored_p = outcome["wilcoxon_vs_process_linear"][sem].get(tier)
            if stored_p is not None:
                assert np.allclose(p, stored_p, atol=1e-5), f"P-val mismatch outcome {sem} {tier}"
            p_raws.append(p)
            keys.append(tier)
            
        _, p_holms, _, _ = multipletests(p_raws, method='holm')
        
        outcome["wilcoxon_vs_process_linear"][sem]["holm_adjusted"] = {}
        for i, k in enumerate(keys):
            outcome["wilcoxon_vs_process_linear"][sem]["holm_adjusted"][k] = float(p_holms[i])
            
    with open("results/metrics/outcome_baseline.json", "w") as f:
        json.dump(outcome, f, indent=2)
        
    # 3. CHECK 2: Model Freeze Sanity (3 tests per semester: RF/XGB/LGBM vs Stage6 Linear)
    for sem, df in [("F19", f19_merged), ("S19", s19_merged)]:
        s6_folds = stage6["results"][f"{sem}-clf"]["Linear"]["macro-F1"]["folds"]
        
        models_cons = get_models(is_baseline=False)
        res_cons = evaluate_models(df, strategy_b, models_cons)
        
        p_raws = []
        keys = []
        for m in models_cons.keys():
            p = run_wilcoxon(s6_folds, res_cons[m]["folds"])
            stored_p = sanity["results"][sem][m]["wilcoxon_pval_vs_linear"]
            assert np.allclose(p, stored_p, atol=1e-5), f"P-val mismatch sanity {sem} {m}"
            p_raws.append(p)
            keys.append(m)
            
        _, p_holms, _, _ = multipletests(p_raws, method='holm')
        
        for i, k in enumerate(keys):
            sanity["results"][sem][k]["wilcoxon_pval_vs_linear_holm_adjusted"] = float(p_holms[i])
            
    with open("results/metrics/model_freeze_sanity.json", "w") as f:
        json.dump(sanity, f, indent=2)

if __name__ == "__main__":
    run_holm()
