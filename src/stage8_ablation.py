import pandas as pd
import numpy as np
import json
import os
import datetime
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon
import statsmodels.stats.multitest as mt

SEED = 42

def get_strategy_b_features():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    return ref["feature_list"]

def get_feature_dimensions(strategy_b_features):
    with open("results/features/feature_dictionary.json") as f:
        f_dict = json.load(f)
        
    dimensions = {"Debugging": [], "Persistence": [], "Efficiency": [], "Progression": []}
    
    for feat in strategy_b_features:
        if feat in f_dict and "dimension" in f_dict[feat]:
            dim = f_dict[feat]["dimension"]
            if dim in dimensions:
                dimensions[dim].append(feat)
                
    return dimensions

def eval_model(df, features):
    X = df[features].values
    y_raw = df["competency_class"].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    folds_scores = []
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        folds_scores.append(float(f1_score(y_test, preds, average='macro', zero_division=0)))
        
    return folds_scores

def run_ablation():
    strategy_b_features = get_strategy_b_features()
    dim_map = get_feature_dimensions(strategy_b_features)
    
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    out_dict = {
        "F19": {},
        "S19": {}
    }
    
    for sem_name, df in [("F19", f19), ("S19", s19)]:
        full_folds = eval_model(df, strategy_b_features)
        full_mean = float(np.mean(full_folds))
        full_std = float(np.std(full_folds))
        
        # Sanity check against Stage 6
        expected_f19 = 0.492
        expected_s19 = 0.499
        if sem_name == "F19" and abs(full_mean - expected_f19) > 0.001:
            raise ValueError(f"F19 full model mean {full_mean} does not reproduce Stage 6 {expected_f19}")
        if sem_name == "S19" and abs(full_mean - expected_s19) > 0.001:
            raise ValueError(f"S19 full model mean {full_mean} does not reproduce Stage 6 {expected_s19}")
            
        out_dict[sem_name]["full_model"] = {
            "mean": full_mean,
            "std": full_std,
            "folds": full_folds,
            "total_features": len(strategy_b_features)
        }
        
        ablation_results = {}
        for dim, dim_feats in dim_map.items():
            ablated_features = [f for f in strategy_b_features if f not in dim_feats]
            
            ablated_folds = eval_model(df, ablated_features)
            ablated_mean = float(np.mean(ablated_folds))
            ablated_std = float(np.std(ablated_folds))
            
            delta_folds = np.array(full_folds) - np.array(ablated_folds)
            mean_delta = float(np.mean(delta_folds))
            
            if full_folds == ablated_folds:
                p_val = 1.0
            else:
                try:
                    stat, p_val = wilcoxon(full_folds, ablated_folds)
                except ValueError:
                    p_val = 1.0
            
            ablation_results[dim] = {
                "ablated_mean": ablated_mean,
                "ablated_std": ablated_std,
                "ablated_folds": ablated_folds,
                "mean_delta": mean_delta,
                "raw_wilcoxon_p": float(p_val),
                "features_removed": len(dim_feats),
                "removed_features_list": dim_feats
            }
            
        # Holm correction
        dims = list(ablation_results.keys())
        pvals = [ablation_results[d]["raw_wilcoxon_p"] for d in dims]
        
        reject, pvals_corrected, _, _ = mt.multipletests(pvals, alpha=0.05, method='holm')
        
        for i, dim in enumerate(dims):
            ablation_results[dim]["holm_adjusted_p"] = float(pvals_corrected[i])
            ablation_results[dim]["significant_drop"] = bool(reject[i] and ablation_results[dim]["mean_delta"] > 0)
            
        out_dict[sem_name]["ablations"] = ablation_results
        
        # Ranking
        ranked_dims = sorted(dims, key=lambda d: ablation_results[d]["mean_delta"], reverse=True)
        out_dict[sem_name]["ranking"] = ranked_dims
        
    f19_top = out_dict["F19"]["ranking"][0]
    s19_top = out_dict["S19"]["ranking"][0]
    out_dict["cross_semester_agreement"] = (f19_top == s19_top)
    out_dict["top_dimension"] = f19_top if f19_top == s19_top else {"F19": f19_top, "S19": s19_top}
    
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage8_ablation.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    # Append to changelog
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog_append = f"\n### {date_str} — Stage 8 Ablation Outcomes\n"
    changelog_append += f"Most important dimension (largest mean delta): F19 = {f19_top}, S19 = {s19_top}.\n"
    if out_dict["cross_semester_agreement"]:
        changelog_append += "There is cross-semester agreement on the top dimension.\n"
    else:
        changelog_append += "There is NO cross-semester agreement on the top dimension.\n"
        
    with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
        f.write(changelog_append)

if __name__ == "__main__":
    run_ablation()
