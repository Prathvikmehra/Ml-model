import os
import json
import pandas as pd
import numpy as np
import warnings

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon

import xgboost as xgb
import lightgbm as lgb

SEED = 42

def compute_outcome_features(main_df, semester):
    runs = main_df[main_df["EventType"] == "Run.Program"].copy()
    runs["Score"] = pd.to_numeric(runs["Score"], errors='coerce').fillna(0.0)
    runs = runs.sort_values(["SubjectID", "ProblemID", "Order"])
    
    subjects = runs["SubjectID"].unique()
    features = []
    
    for subj in subjects:
        subj_runs = runs[runs["SubjectID"] == subj]
        problems = subj_runs["ProblemID"].unique()
        
        max_scores = []
        solved_count = 0
        attempts_to_solve = []
        total_attempts = len(subj_runs)
        
        for prob in problems:
            pr = subj_runs[subj_runs["ProblemID"] == prob]
            scores_arr = pr["Score"].values
            
            max_score = float(np.max(scores_arr))
            max_scores.append(max_score)
            
            solved_mask = scores_arr >= 1.0 - 1e-9
            if solved_mask.any():
                solved_count += 1
                first_succ = int(np.argmax(solved_mask)) + 1
                attempts_to_solve.append(first_succ)
                
        n_probs = len(problems)
        
        f_dict = {
            "SubjectID": subj,
            "mean_max_score": float(np.mean(max_scores)) if n_probs > 0 else np.nan,
            "n_solved": solved_count,
            "frac_solved": solved_count / n_probs if n_probs > 0 else np.nan,
            "mean_attempts_to_first_success": float(np.mean(attempts_to_solve)) if attempts_to_solve else np.nan,
            "total_attempts": total_attempts
        }
        features.append(f_dict)
        
    feat_df = pd.DataFrame(features)
    
    # Check Tier 1 NaNs
    t1_cols = ["mean_max_score", "frac_solved", "n_solved"]
    if feat_df[t1_cols].isna().any().any():
        raise ValueError(f"{semester}: Tier 1 features contain NaNs!")
        
    # Sentinel for Tier 2
    max_eff = feat_df["mean_attempts_to_first_success"].max()
    sentinel = 1.5 * max_eff
    feat_df["mean_attempts_to_first_success"] = feat_df["mean_attempts_to_first_success"].fillna(sentinel)
    
    return feat_df, float(sentinel)

def get_models(is_baseline=True):
    if is_baseline:
        return {
            "Linear": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
            "RandomForest": RandomForestClassifier(random_state=SEED),
            "XGBoost": xgb.XGBClassifier(random_state=SEED, eval_metric='mlogloss'),
            "LightGBM": lgb.LGBMClassifier(random_state=SEED, verbose=-1)
        }
    else:
        return {
            "RandomForest": RandomForestClassifier(random_state=SEED, max_depth=4, n_estimators=200, min_samples_leaf=10),
            "XGBoost": xgb.XGBClassifier(random_state=SEED, eval_metric='mlogloss', max_depth=3, n_estimators=200, learning_rate=0.05, min_child_weight=5),
            "LightGBM": lgb.LGBMClassifier(random_state=SEED, verbose=-1, max_depth=3, num_leaves=8, n_estimators=200, min_child_samples=15)
        }

def evaluate_models(df, features, models):
    X = df[features].values
    y_raw = df["competency_class"].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    results = {m: {"macro-F1": []} for m in models}
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        for m_name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            results[m_name]["macro-F1"].append(float(f1_score(y_test, preds, average='macro', zero_division=0)))
            
    summary = {}
    for m in models:
        summary[m] = {
            "mean": float(np.mean(results[m]["macro-F1"])),
            "std": float(np.std(results[m]["macro-F1"])),
            "folds": results[m]["macro-F1"]
        }
        
    return summary

def run_wilcoxon(folds1, folds2):
    if folds1 == folds2:
        return 1.0
    try:
        stat, p = wilcoxon(folds1, folds2)
        return float(p)
    except ValueError:
        return 1.0

def main():
    # Load Stage 6 reference
    with open("results/metrics/stage6_model_selection.json") as f:
        stage6_ref = json.load(f)
        
    strategy_b_features = stage6_ref["feature_list"]
    
    f19_main = pd.read_csv("data/raw/F19/MainTable.csv")
    s19_main = pd.read_csv("data/raw/S19/MainTable.csv")
    
    f19_out, f19_sentinel = compute_outcome_features(f19_main, "F19")
    s19_out, s19_sentinel = compute_outcome_features(s19_main, "S19")
    
    # Load imputed features to get the exact same row order & competency_class
    f19_base = pd.read_csv("data/processed/f19_features_imputed.csv")[["SubjectID", "competency_class"] + strategy_b_features]
    s19_base = pd.read_csv("data/processed/s19_features_imputed.csv")[["SubjectID", "competency_class"] + strategy_b_features]
    
    f19_merged = pd.merge(f19_base, f19_out, on="SubjectID", how="left")
    s19_merged = pd.merge(s19_base, s19_out, on="SubjectID", how="left")
    
    tier1_cols = ["mean_max_score", "frac_solved", "n_solved"]
    tier2_cols = tier1_cols + ["mean_attempts_to_first_success", "total_attempts"]
    
    # CHECK 1
    out_dict1 = {
        "sentinels": {"F19": f19_sentinel, "S19": s19_sentinel},
        "Tier1_zero_NaNs": not f19_merged[tier1_cols].isna().any().any() and not s19_merged[tier1_cols].isna().any().any(),
        "solved_definition": "Score >= 1.0 - 1e-9 (matches Stage 4)",
        "results": {"F19": {}, "S19": {}},
        "wilcoxon_vs_process_linear": {"F19": {}, "S19": {}}
    }
    
    for sem_name, df in [("F19", f19_merged), ("S19", s19_merged)]:
        stage6_linear_folds = stage6_ref["results"][f"{sem_name}-clf"]["Linear"]["macro-F1"]["folds"]
        
        models_t1 = get_models(is_baseline=True)
        res_t1 = evaluate_models(df, tier1_cols, models_t1)
        out_dict1["results"][sem_name]["Tier1"] = res_t1
        out_dict1["wilcoxon_vs_process_linear"][sem_name]["Tier1"] = run_wilcoxon(stage6_linear_folds, res_t1["Linear"]["folds"])
        
        models_t2 = get_models(is_baseline=True)
        res_t2 = evaluate_models(df, tier2_cols, models_t2)
        out_dict1["results"][sem_name]["Tier2"] = res_t2
        out_dict1["wilcoxon_vs_process_linear"][sem_name]["Tier2"] = run_wilcoxon(stage6_linear_folds, res_t2["Linear"]["folds"])
        
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/outcome_baseline.json", "w") as f:
        json.dump(out_dict1, f, indent=2)
        
    # CHECK 2
    out_dict2 = {
        "results": {"F19": {}, "S19": {}},
        "linear_still_wins": {"F19": False, "S19": False}
    }
    
    for sem_name, df in [("F19", f19_merged), ("S19", s19_merged)]:
        stage6_linear_score = stage6_ref["results"][f"{sem_name}-clf"]["Linear"]["macro-F1"]["mean"]
        stage6_linear_folds = stage6_ref["results"][f"{sem_name}-clf"]["Linear"]["macro-F1"]["folds"]
        
        models_cons = get_models(is_baseline=False)
        res_cons = evaluate_models(df, strategy_b_features, models_cons)
        
        out_dict2["results"][sem_name] = {}
        
        linear_won = True
        for m in models_cons:
            mean_cons = res_cons[m]["mean"]
            mean_def = stage6_ref["results"][f"{sem_name}-clf"][m]["macro-F1"]["mean"]
            p_val = run_wilcoxon(stage6_linear_folds, res_cons[m]["folds"])
            
            out_dict2["results"][sem_name][m] = {
                "conservative_score": mean_cons,
                "default_score": mean_def,
                "process_linear_score": stage6_linear_score,
                "wilcoxon_pval_vs_linear": p_val
            }
            
            if mean_cons > stage6_linear_score:
                linear_won = False
                
        out_dict2["linear_still_wins"][sem_name] = linear_won
        
    with open("results/metrics/model_freeze_sanity.json", "w") as f:
        json.dump(out_dict2, f, indent=2)
        
if __name__ == "__main__":
    main()
