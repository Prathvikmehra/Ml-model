import optuna
import pandas as pd
import numpy as np
import json
import warnings
import os
import datetime
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
from scipy.stats import wilcoxon
import sklearn

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42

def get_strategy_b():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    return ref["feature_list"]

def eval_clf(model, X_test, y_test, y_classes):
    preds = model.predict(X_test)
    metrics = {
        "Accuracy": float(accuracy_score(y_test, preds)),
        "Precision": float(precision_score(y_test, preds, average='macro', zero_division=0)),
        "Recall": float(recall_score(y_test, preds, average='macro', zero_division=0)),
        "macro-F1": float(f1_score(y_test, preds, average='macro', zero_division=0))
    }
    try:
        probas = model.predict_proba(X_test)
        y_test_bin = label_binarize(y_test, classes=y_classes)
        if len(y_classes) > 2:
            metrics["macro ROC-AUC"] = float(roc_auc_score(y_test_bin, probas, average='macro', multi_class='ovr'))
        else:
            # Binary fallback
            metrics["macro ROC-AUC"] = float(roc_auc_score(y_test, probas[:, 1]))
    except ValueError:
        metrics["macro ROC-AUC"] = 0.0
    return metrics

def eval_reg(model, X_test, y_test):
    preds = model.predict(X_test)
    metrics = {
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "MAE": float(mean_absolute_error(y_test, preds)),
        "R2": float(r2_score(y_test, preds))
    }
    return metrics

def run_clf_tuning(df, features):
    X = df[features].values
    y_raw = df["competency_class"].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    y_classes = np.unique(y)
    
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    baseline_metrics = {"Accuracy": [], "Precision": [], "Recall": [], "macro-F1": [], "macro ROC-AUC": []}
    tuned_metrics = {"Accuracy": [], "Precision": [], "Recall": [], "macro-F1": [], "macro ROC-AUC": []}
    
    fold_best_params = []
    
    for outer_train_idx, outer_test_idx in outer_cv.split(X, y):
        X_out_train, X_out_test = X[outer_train_idx], X[outer_test_idx]
        y_out_train, y_out_test = y[outer_train_idx], y[outer_test_idx]
        
        # Baseline
        base_model = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))])
        base_model.fit(X_out_train, y_out_train)
        base_res = eval_clf(base_model, X_out_test, y_out_test, y_classes)
        for k in baseline_metrics:
            baseline_metrics[k].append(base_res[k])
            
        # Tuning
        def objective(trial):
            C = trial.suggest_float('C', 1e-3, 1e2, log=True)
            penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
            cw = trial.suggest_categorical('class_weight', [None, 'balanced'])
            
            inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            scores = []
            for in_train, in_val in inner_cv.split(X_out_train, y_out_train):
                model = Pipeline([
                    ("scaler", StandardScaler()), 
                    ("model", OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=SEED, solver='liblinear', C=C, penalty=penalty, class_weight=cw)))
                ])
                # Suppress convergence warnings during tuning
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_out_train[in_train], y_out_train[in_train])
                val_preds = model.predict(X_out_train[in_val])
                scores.append(f1_score(y_out_train[in_val], val_preds, average='macro', zero_division=0))
            return float(np.mean(scores))
            
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=50)
        
        best_p = study.best_params
        fold_best_params.append({k: (v if v is not None else "None") for k, v in best_p.items()})
        
        tuned_model = Pipeline([
            ("scaler", StandardScaler()), 
            ("model", OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=SEED, solver='liblinear', **best_p)))
        ])
        tuned_model.fit(X_out_train, y_out_train)
        tuned_res = eval_clf(tuned_model, X_out_test, y_out_test, y_classes)
        
        for k in tuned_metrics:
            tuned_metrics[k].append(tuned_res[k])
            
    return baseline_metrics, tuned_metrics, fold_best_params

def run_reg_tuning(df, features):
    X = df[features].values
    y = df["X-Grade"].values
    
    outer_cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
    
    baseline_metrics = {"RMSE": [], "MAE": [], "R2": []}
    tuned_metrics = {"RMSE": [], "MAE": [], "R2": []}
    
    fold_best_params = []
    
    for outer_train_idx, outer_test_idx in outer_cv.split(X):
        X_out_train, X_out_test = X[outer_train_idx], X[outer_test_idx]
        y_out_train, y_out_test = y[outer_train_idx], y[outer_test_idx]
        
        # Baseline
        base_model = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        base_model.fit(X_out_train, y_out_train)
        base_res = eval_reg(base_model, X_out_test, y_out_test)
        for k in baseline_metrics:
            baseline_metrics[k].append(base_res[k])
            
        # Tuning
        def objective(trial):
            alpha = trial.suggest_float('alpha', 1e-4, 1e1, log=True)
            l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)
            
            inner_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
            scores = []
            for in_train, in_val in inner_cv.split(X_out_train):
                model = Pipeline([
                    ("scaler", StandardScaler()), 
                    ("model", ElasticNet(random_state=SEED, alpha=alpha, l1_ratio=l1_ratio))
                ])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_out_train[in_train], y_out_train[in_train])
                val_preds = model.predict(X_out_train[in_val])
                scores.append(np.sqrt(mean_squared_error(y_out_train[in_val], val_preds)))
            return float(np.mean(scores))
            
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=50)
        
        best_p = study.best_params
        fold_best_params.append(best_p)
        
        tuned_model = Pipeline([
            ("scaler", StandardScaler()), 
            ("model", ElasticNet(random_state=SEED, **best_p))
        ])
        tuned_model.fit(X_out_train, y_out_train)
        tuned_res = eval_reg(tuned_model, X_out_test, y_out_test)
        
        for k in tuned_metrics:
            tuned_metrics[k].append(tuned_res[k])
            
    return baseline_metrics, tuned_metrics, fold_best_params

def summarize_metrics(metrics):
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v} for k, v in metrics.items()}

def compute_recommendation(base_folds, tuned_folds, higher_better):
    if base_folds == tuned_folds:
        return 1.0, "keep baseline \u2014 no supported gain."
    try:
        stat, p = wilcoxon(base_folds, tuned_folds)
    except ValueError:
        p = 1.0
        
    mean_base = float(np.mean(base_folds))
    mean_tuned = float(np.mean(tuned_folds))
    
    tuned_wins = (mean_tuned > mean_base) if higher_better else (mean_tuned < mean_base)
    
    if tuned_wins and p < 0.05:
        return float(p), "adopt tuned"
    else:
        return float(p), "keep baseline \u2014 no supported gain."

def get_modal_params(fold_best_params):
    if not fold_best_params:
        return {}
        
    keys = fold_best_params[0].keys()
    modal = {}
    from collections import Counter
    for k in keys:
        vals = [p[k] for p in fold_best_params]
        if all(isinstance(v, (int, float)) for v in vals):
            modal[k] = float(np.mean(vals))
        else:
            most_common = Counter(vals).most_common(1)[0][0]
            modal[k] = None if most_common == "None" else most_common
    return modal

def main():
    features = get_strategy_b()
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    tasks = {
        "F19-clf": ("clf", f19),
        "S19-clf": ("clf", s19),
        "F19-reg": ("reg", f19),
        "S19-reg": ("reg", s19)
    }
    
    out_dict = {
        "seed": SEED,
        "library_versions": {
            "sklearn": sklearn.__version__,
            "optuna": optuna.__version__
        },
        "search_spaces": {
            "clf": "C: loguniform[1e-3, 1e2], penalty: {l1, l2}, solver: liblinear, class_weight: {None, 'balanced'}",
            "reg": "alpha: loguniform[1e-4, 1e1], l1_ratio: uniform[0, 1]"
        },
        "results": {}
    }
    
    any_adopted = False
    
    for task_name, (ttype, df) in tasks.items():
        if ttype == "clf":
            base, tuned, fold_params = run_clf_tuning(df, features)
            primary_metric = "macro-F1"
            higher_better = True
        else:
            base, tuned, fold_params = run_reg_tuning(df, features)
            primary_metric = "RMSE"
            higher_better = False
            
        base_sum = summarize_metrics(base)
        tuned_sum = summarize_metrics(tuned)
        
        pval, rec = compute_recommendation(base[primary_metric], tuned[primary_metric], higher_better)
        
        if rec == "adopt tuned":
            any_adopted = True
            
        modal_params = get_modal_params(fold_params)
        
        out_dict["results"][task_name] = {
            "baseline": base_sum,
            "tuned": tuned_sum,
            "per_outer_fold_best_params": fold_params,
            "modal_params": modal_params,
            "wilcoxon_pval": pval,
            "recommendation": rec
        }
        
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage7_tuning.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    # Append to changelog
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog_append = f"\n### {date_str} — Stage 7 Tuning Outcome\n"
    if any_adopted:
        changelog_append += "Decision: Tuning resulted in a supported gain for at least one configuration. Adopted tuned hyper-parameters.\n"
    else:
        changelog_append += "Decision: Tuning showed no supported gain across all configurations (p > 0.05 or baseline won). Baseline retained.\n"
        
    with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
        f.write(changelog_append)
        
if __name__ == "__main__":
    main()
