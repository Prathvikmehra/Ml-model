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

def run_standalone():
    strategy_b_features = get_strategy_b_features()
    dim_map = get_feature_dimensions(strategy_b_features)
    
    with open("results/metrics/stage8_ablation.json") as f:
        stage8 = json.load(f)
    
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    out_dict = {
        "F19": {},
        "S19": {}
    }
    
    for sem_name, df in [("F19", f19), ("S19", s19)]:
        stage8_full_folds = stage8[sem_name]["full_model"]["folds"]
        stage8_full_mean = stage8[sem_name]["full_model"]["mean"]
        
        # Verify full model matches Stage 6 and Stage 8 exactly by evaluating it again
        current_full_folds = eval_model(df, strategy_b_features)
        
        # Verify it matches expected 0.492/0.499
        expected_full = 0.492 if sem_name == "F19" else 0.499
        if abs(np.mean(current_full_folds) - expected_full) > 0.001:
            raise ValueError(f"{sem_name} full model mean {np.mean(current_full_folds)} does not match {expected_full}")
            
        if not np.allclose(stage8_full_folds, current_full_folds):
            raise ValueError(f"{sem_name} full model folds differ from Stage 8")
        
        out_dict[sem_name]["reference"] = {
            "full_model": {
                "mean": stage8_full_mean,
                "folds": stage8_full_folds
            }
        }
        
        # Run solved_any standalone
        solved_any_folds = eval_model(df, ["solved_any"])
        solved_any_mean = float(np.mean(solved_any_folds))
        out_dict[sem_name]["reference"]["solved_any_only"] = {
            "mean": solved_any_mean,
            "folds": solved_any_folds,
            "note": "Quantifies the baseline signal from merely solving any problem."
        }
        
        dim_results = {}
        for dim, dim_feats in dim_map.items():
            # Exclude solved_any
            standalone_feats = [f for f in dim_feats if f != "solved_any"]
            
            standalone_folds = eval_model(df, standalone_feats)
            standalone_mean = float(np.mean(standalone_folds))
            standalone_std = float(np.std(standalone_folds))
            
            # Significance: full model folds vs standalone folds
            if stage8_full_folds == standalone_folds:
                p_val = 1.0
            else:
                try:
                    stat, p_val = wilcoxon(stage8_full_folds, standalone_folds)
                except ValueError:
                    p_val = 1.0
                    
            dim_results[dim] = {
                "standalone_mean": standalone_mean,
                "standalone_std": standalone_std,
                "standalone_folds": standalone_folds,
                "features_used": standalone_feats,
                "features_count": len(standalone_feats),
                "raw_wilcoxon_p_vs_full": float(p_val),
                "leave_one_out_delta_from_stage8": stage8[sem_name]["ablations"][dim]["mean_delta"]
            }
            
        # Holm correction across the 4 dimensions
        dims = list(dim_results.keys())
        pvals = [dim_results[d]["raw_wilcoxon_p_vs_full"] for d in dims]
        
        reject, pvals_corrected, _, _ = mt.multipletests(pvals, alpha=0.05, method='holm')
        
        for i, dim in enumerate(dims):
            dim_results[dim]["holm_adjusted_p_vs_full"] = float(pvals_corrected[i])
            dim_results[dim]["significant_difference"] = bool(reject[i])
            
        out_dict[sem_name]["standalone_dimensions"] = dim_results
        
        # Rankings
        ranked_dims = sorted(dims, key=lambda d: dim_results[d]["standalone_mean"], reverse=True)
        out_dict[sem_name]["standalone_ranking"] = ranked_dims
        out_dict[sem_name]["leave_one_out_ranking"] = stage8[sem_name]["ranking"]
        
        out_dict[sem_name]["rankings_agree"] = (ranked_dims == stage8[sem_name]["ranking"])
        
    f19_top = out_dict["F19"]["standalone_ranking"][0]
    s19_top = out_dict["S19"]["standalone_ranking"][0]
    out_dict["cross_semester_agreement_standalone"] = (f19_top == s19_top)
    
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage8b_dimension_standalone.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    # Append to changelog
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog_append = f"\n### {date_str} — Stage 8b Dimension Standalone Outcomes\n"
    changelog_append += f"Most important STANDALONE dimension: F19 = {f19_top}, S19 = {s19_top}.\n"
    if out_dict["cross_semester_agreement_standalone"]:
        changelog_append += "There is cross-semester agreement on the top standalone dimension.\n"
    else:
        changelog_append += "There is NO cross-semester agreement on the top standalone dimension.\n"
        
    for sem in ["F19", "S19"]:
        if out_dict[sem]["rankings_agree"]:
            changelog_append += f"In {sem}, the standalone ranking AGREES with the leave-one-out ranking.\n"
        else:
            changelog_append += f"In {sem}, the standalone ranking DIFFERS from the leave-one-out ranking.\n"
            
    with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
        f.write(changelog_append)

if __name__ == "__main__":
    run_standalone()
