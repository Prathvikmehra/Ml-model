import argparse
import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

SEED = 42

def load_data():
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    with open("results/features/feature_dictionary.json") as f:
        feat_dict = json.load(f)
    return f19, s19, feat_dict

def evaluate_classification(df, features, target_col="competency_class"):
    X = df[features].values
    y = df[target_col].values
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    metrics = {"Accuracy": [], "Precision": [], "Recall": [], "macro-F1": [], "macro ROC-AUC": []}
    
    classes = np.unique(y)
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        clf = RandomForestClassifier(random_state=SEED)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        
        metrics["Accuracy"].append(float(accuracy_score(y_test, preds)))
        metrics["Precision"].append(float(precision_score(y_test, preds, average='macro', zero_division=0)))
        metrics["Recall"].append(float(recall_score(y_test, preds, average='macro', zero_division=0)))
        metrics["macro-F1"].append(float(f1_score(y_test, preds, average='macro', zero_division=0)))
        
        try:
            probas = clf.predict_proba(X_test)
            y_test_bin = label_binarize(y_test, classes=clf.classes_)
            auc = roc_auc_score(y_test_bin, probas, average='macro', multi_class='ovr')
            metrics["macro ROC-AUC"].append(float(auc))
        except ValueError:
            metrics["macro ROC-AUC"].append(0.0)
            
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in metrics.items()}
    return summary, summary["macro-F1"]["mean"]

def evaluate_regression(df, features, target_col="X-Grade"):
    X = df[features].values
    y = df[target_col].values
    
    cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
    metrics = {"RMSE": [], "MAE": [], "R2": []}
    
    for train_idx, test_idx in cv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        reg = RandomForestRegressor(random_state=SEED)
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        metrics["RMSE"].append(float(rmse))
        metrics["MAE"].append(float(mae))
        metrics["R2"].append(float(r2))
        
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in metrics.items()}
    return summary, summary["RMSE"]["mean"]

def get_strategies(feat_dict, df_cols):
    strat_a = []
    strat_b = []
    
    for f, info in feat_dict.items():
        if info["type"] == "raw_count":
            strat_a.append(f)
        elif info["type"] == "normalized_ratio":
            strat_b.append(f)
            
    indicators = ["solved_any"]
    if "had_any_error" in df_cols:
        indicators.append("had_any_error")
        
    strat_a.extend(indicators)
    strat_b.extend(indicators)
    
    dims_a = set(feat_dict[f]["dimension"] for f in strat_a if f in feat_dict)
    dims_b = set(feat_dict[f]["dimension"] for f in strat_b if f in feat_dict)
    
    print(f"Strategy A dimensions covered: {list(dims_a)}")
    print(f"Strategy B dimensions covered: {list(dims_b)}")
    
    return strat_a, strat_b

def main():
    f19, s19, feat_dict = load_data()
    
    strat_a, strat_b = get_strategies(feat_dict, f19.columns)
    
    evals = {
        "F19-clf": ("clf", f19),
        "S19-clf": ("clf", s19),
        "F19-reg": ("reg", f19),
        "S19-reg": ("reg", s19)
    }
    
    results = {"Strategy_A": {}, "Strategy_B": {}}
    scores = {"Strategy_A": {}, "Strategy_B": {}}
    
    for task_name, (task_type, df) in evals.items():
        if task_type == "clf":
            res_a, score_a = evaluate_classification(df, strat_a)
            res_b, score_b = evaluate_classification(df, strat_b)
        else:
            res_a, score_a = evaluate_regression(df, strat_a)
            res_b, score_b = evaluate_regression(df, strat_b)
            
        results["Strategy_A"][task_name] = res_a
        results["Strategy_B"][task_name] = res_b
        scores["Strategy_A"][task_name] = score_a
        scores["Strategy_B"][task_name] = score_b
        
    ranks = {}
    wins = {"Strategy_A": 0, "Strategy_B": 0}
    
    for task_name, (task_type, _) in evals.items():
        val_a = scores["Strategy_A"][task_name]
        val_b = scores["Strategy_B"][task_name]
        
        if task_type == "clf":
            winner = "Strategy_A" if val_a > val_b else "Strategy_B"
            rank_a = 1 if val_a > val_b else 2
            rank_b = 2 if val_a > val_b else 1
        else:
            winner = "Strategy_A" if val_a < val_b else "Strategy_B"
            rank_a = 1 if val_a < val_b else 2
            rank_b = 2 if val_a < val_b else 1
            
        wins[winner] += 1
        ranks[task_name] = {"Strategy_A_rank": rank_a, "Strategy_B_rank": rank_b, "Strategy_A_score": val_a, "Strategy_B_score": val_b, "Winner": winner}
        
    if wins["Strategy_A"] == 4:
        winner_final = "Strategy_A"
        justification = "Strategy A won the primary metric across all 4 evaluations."
    elif wins["Strategy_B"] == 4:
        winner_final = "Strategy_B"
        justification = "Strategy B won the primary metric across all 4 evaluations."
    else:
        avg_rank_a = np.mean([ranks[t]["Strategy_A_rank"] for t in evals])
        avg_rank_b = np.mean([ranks[t]["Strategy_B_rank"] for t in evals])
        
        if avg_rank_a < avg_rank_b:
            winner_final = "Strategy_A"
            justification = f"Disagreement in wins (A:{wins['Strategy_A']}, B:{wins['Strategy_B']}). Strategy A selected on average rank ({avg_rank_a} vs {avg_rank_b})."
        else:
            winner_final = "Strategy_B"
            justification = f"Disagreement in wins (A:{wins['Strategy_A']}, B:{wins['Strategy_B']}). Strategy B selected on average rank ({avg_rank_b} vs {avg_rank_a})."
            
    out_dict = {
        "dataset_version": "v1.0 (after S19 dedup)",
        "seed": SEED,
        "declared_ranking_metric": "classification -> macro-F1 (higher better), regression -> RMSE (lower better)",
        "strategies": {
            "Strategy_A": strat_a,
            "Strategy_B": strat_b
        },
        "results": results,
        "rank_table": ranks,
        "selected_strategy": winner_final,
        "justification": justification,
        "log_note": "sentinels/imputation here use full-semester stats — fine for this within-semester screen; at Stage 9 any imputation stat MUST be fit on the training semester only."
    }
    
    out_dir = "results/metrics"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "stage5_feature_strategy.json"), "w") as f:
        json.dump(out_dict, f, indent=2)
        
if __name__ == "__main__":
    main()
