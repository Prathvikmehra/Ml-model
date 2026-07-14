import argparse
import os
import json
import pandas as pd
import numpy as np
import warnings

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import label_binarize
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import xgboost as xgb
import lightgbm as lgb
import sklearn

SEED = 42

def load_data():
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    with open("results/features/feature_dictionary.json") as f:
        feat_dict = json.load(f)
    return f19, s19, feat_dict

def get_strategy_b(feat_dict, df_cols):
    strat_b = [f for f, info in feat_dict.items() if info["type"] == "normalized_ratio"]
    indicators = ["solved_any"]
    if "had_any_error" in df_cols:
        indicators.append("had_any_error")
    strat_b.extend(indicators)
    return strat_b

def evaluate_models_classification(df, features, target_col="competency_class"):
    X = df[features].values
    y_raw = df[target_col].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    models = {
        "Linear": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
        "RandomForest": RandomForestClassifier(random_state=SEED),
        "XGBoost": xgb.XGBClassifier(random_state=SEED, eval_metric='mlogloss'),
        "LightGBM": lgb.LGBMClassifier(random_state=SEED, verbose=-1)
    }
    
    results = {m: {"Accuracy": [], "Precision": [], "Recall": [], "macro-F1": [], "macro ROC-AUC": []} for m in models}
    
    warnings_log = []
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        for m_name, model in models.items():
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(X_train, y_train)
                for warn in w:
                    warnings_log.append(f"{m_name} fold warning: {warn.message}")
            
            preds = model.predict(X_test)
            
            results[m_name]["Accuracy"].append(float(accuracy_score(y_test, preds)))
            results[m_name]["Precision"].append(float(precision_score(y_test, preds, average='macro', zero_division=0)))
            results[m_name]["Recall"].append(float(recall_score(y_test, preds, average='macro', zero_division=0)))
            results[m_name]["macro-F1"].append(float(f1_score(y_test, preds, average='macro', zero_division=0)))
            
            try:
                probas = model.predict_proba(X_test)
                y_test_bin = label_binarize(y_test, classes=np.unique(y))
                auc = roc_auc_score(y_test_bin, probas, average='macro', multi_class='ovr')
                results[m_name]["macro ROC-AUC"].append(float(auc))
            except ValueError:
                results[m_name]["macro ROC-AUC"].append(0.0)
                
    summary = {}
    for m in models:
        summary[m] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in results[m].items()}
        
    return summary, warnings_log

def evaluate_models_regression(df, features, target_col="X-Grade"):
    X = df[features].values
    y = df[target_col].values
    
    cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
    
    models = {
        "Linear": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "RandomForest": RandomForestRegressor(random_state=SEED),
        "XGBoost": xgb.XGBRegressor(random_state=SEED),
        "LightGBM": lgb.LGBMRegressor(random_state=SEED, verbose=-1)
    }
    
    results = {m: {"RMSE": [], "MAE": [], "R2": []} for m in models}
    warnings_log = []
    
    for train_idx, test_idx in cv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        for m_name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))
            
            results[m_name]["RMSE"].append(rmse)
            results[m_name]["MAE"].append(mae)
            results[m_name]["R2"].append(r2)
            
    summary = {}
    for m in models:
        summary[m] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in results[m].items()}
        
    return summary, warnings_log

def compute_wilcoxon(results, metric, higher_is_better):
    models = list(results.keys())
    pairs = []
    for i in range(len(models)):
        for j in range(i+1, len(models)):
            pairs.append((models[i], models[j]))
            
    pvals = []
    differences = []
    
    for m1, m2 in pairs:
        m1_scores = results[m1][metric]["folds"]
        m2_scores = results[m2][metric]["folds"]
        
        if m1_scores == m2_scores:
            pvals.append(1.0)
        else:
            try:
                stat, p = wilcoxon(m1_scores, m2_scores)
                pvals.append(p)
            except ValueError:
                pvals.append(1.0)
                
    reject, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='holm')
    
    stats_out = []
    for (m1, m2), p, p_adj, r in zip(pairs, pvals, pvals_corrected, reject):
        m1_mean = results[m1][metric]["mean"]
        m2_mean = results[m2][metric]["mean"]
        
        if higher_is_better:
            winner = m1 if m1_mean > m2_mean else m2
        else:
            winner = m1 if m1_mean < m2_mean else m2
            
        stats_out.append({
            "pair": f"{m1} vs {m2}",
            "raw_pval": float(p),
            "holm_adjusted_pval": float(p_adj),
            "significant": bool(r),
            "winner_if_significant": winner if r else "Tie"
        })
        
    return stats_out

def main():
    f19, s19, feat_dict = load_data()
    features = get_strategy_b(feat_dict, f19.columns)
    
    evals = {
        "F19-clf": ("clf", f19),
        "S19-clf": ("clf", s19),
        "F19-reg": ("reg", f19),
        "S19-reg": ("reg", s19)
    }
    
    all_results = {}
    all_stats = {}
    all_warnings = {}
    
    best_models = {}
    
    for task, (ttype, df) in evals.items():
        if ttype == "clf":
            res, warns = evaluate_models_classification(df, features)
            primary_metric = "macro-F1"
            higher_is_better = True
        else:
            res, warns = evaluate_models_regression(df, features)
            primary_metric = "RMSE"
            higher_is_better = False
            
        stats = compute_wilcoxon(res, primary_metric, higher_is_better)
        
        all_results[task] = res
        all_stats[task] = stats
        all_warnings[task] = warns
        
        best_val = None
        best_model = None
        
        for m in res:
            val = res[m][primary_metric]["mean"]
            if best_val is None:
                best_val = val
                best_model = m
            else:
                if higher_is_better and val > best_val:
                    best_val = val
                    best_model = m
                elif not higher_is_better and val < best_val:
                    best_val = val
                    best_model = m
                    
        best_models[task] = best_model
        
    wins = {m: list(best_models.values()).count(m) for m in ["Linear", "RandomForest", "XGBoost", "LightGBM"]}
    
    ranks = {}
    for task, (ttype, _) in evals.items():
        primary_metric = "macro-F1" if ttype == "clf" else "RMSE"
        higher = True if ttype == "clf" else False
        
        scores = {m: all_results[task][m][primary_metric]["mean"] for m in ["Linear", "RandomForest", "XGBoost", "LightGBM"]}
        sorted_models = sorted(scores.keys(), key=lambda x: scores[x], reverse=higher)
        
        ranks[task] = {m: sorted_models.index(m) + 1 for m in sorted_models}
        
    avg_ranks = {m: np.mean([ranks[t][m] for t in evals]) for m in ["Linear", "RandomForest", "XGBoost", "LightGBM"]}
    
    if max(wins.values()) == 4:
        winner = [m for m, w in wins.items() if w == 4][0]
        justification = f"{winner} won all 4 evaluations on the primary metric."
    else:
        winner = min(avg_ranks, key=avg_ranks.get)
        justification = f"Disagreement in best models: {best_models}. {winner} selected based on best average rank ({avg_ranks[winner]})."
        
    out_dict = {
        "seed": SEED,
        "strategy": "Strategy B",
        "feature_list": features,
        "library_versions": {
            "sklearn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__
        },
        "declared_ranking_metric": "classification -> macro-F1 (higher better), regression -> RMSE (lower better)",
        "results": all_results,
        "statistical_tests": all_stats,
        "best_models_per_evaluation": best_models,
        "rank_table": ranks,
        "average_ranks": avg_ranks,
        "final_frozen_architecture": winner,
        "justification": justification,
        "warnings": all_warnings
    }
    
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage6_model_selection.json", "w") as f:
        json.dump(out_dict, f, indent=2)

if __name__ == "__main__":
    main()
