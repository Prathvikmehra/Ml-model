import json
import pandas as pd
import numpy as np
import os
import shutil
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
import warnings
import xgboost as xgb
import lightgbm as lgb

SEED = 42

def get_strategy_b_features():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    return ref["feature_list"]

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
    max_eff = feat_df["mean_attempts_to_first_success"].max()
    sentinel = 1.5 * max_eff
    feat_df["mean_attempts_to_first_success"] = feat_df["mean_attempts_to_first_success"].fillna(sentinel)
    return feat_df

def run_kappa_addendum():
    strategy_b = get_strategy_b_features()
    
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    ###################################################################
    # 1. Update outcome_baseline.json
    ###################################################################
    if not os.path.exists("results/metrics/outcome_baseline.pre_kappa.json"):
        shutil.copy("results/metrics/outcome_baseline.json", "results/metrics/outcome_baseline.pre_kappa.json")

    with open("results/metrics/outcome_baseline.json", "r") as f:
        out_base = json.load(f)
        
    f19_main = pd.read_csv("data/raw/F19/MainTable.csv")
    s19_main = pd.read_csv("data/raw/S19/MainTable.csv")
    f19_out = compute_outcome_features(f19_main, "F19")
    s19_out = compute_outcome_features(s19_main, "S19")
    
    f19_merged = pd.merge(f19[["SubjectID", "competency_class"] + strategy_b], f19_out, on="SubjectID", how="left")
    s19_merged = pd.merge(s19[["SubjectID", "competency_class"] + strategy_b], s19_out, on="SubjectID", how="left")
    
    tier1_cols = ["mean_max_score", "frac_solved", "n_solved"]
    tier2_cols = tier1_cols + ["mean_attempts_to_first_success", "total_attempts"]
    
    le = LabelEncoder()
    # Compute kappa for CHECK 1
    for sem_name, df in [("F19", f19_merged), ("S19", s19_merged)]:
        y = le.fit_transform(df["competency_class"].values)
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
        
        for tier_name, cols in [("Tier1", tier1_cols), ("Tier2", tier2_cols)]:
            models = get_models(is_baseline=True)
            X = df[cols].values
            for m_name, model in models.items():
                kappas = []
                f1s = []
                for train_idx, test_idx in cv.split(X, y):
                    model.fit(X[train_idx], y[train_idx])
                    preds = model.predict(X[test_idx])
                    kappas.append(cohen_kappa_score(y[test_idx], preds))
                    f1s.append(f1_score(y[test_idx], preds, average='macro'))
                
                stored_f1_mean = out_base["results"][sem_name][tier_name][m_name]["mean"]
                assert np.allclose(np.mean(f1s), stored_f1_mean, atol=1e-12), f"F1 mismatch in outcome_baseline {sem_name} {tier_name} {m_name}"
                
                # Insert kappa into existing JSON
                out_base["results"][sem_name][tier_name][m_name]["cohen_kappa"] = {
                    "mean": float(np.mean(kappas)),
                    "std": float(np.std(kappas)),
                    "folds": kappas
                }
                
    with open("results/metrics/outcome_baseline.json", "w") as f:
        json.dump(out_base, f, indent=2)

    ###################################################################
    # 2. Update stage9_cross_semester.json
    ###################################################################
    if not os.path.exists("results/metrics/stage9_cross_semester.pre_kappa.json"):
        shutil.copy("results/metrics/stage9_cross_semester.json", "results/metrics/stage9_cross_semester.pre_kappa.json")

    with open("results/metrics/stage9_cross_semester.json", "r") as f:
        stage9 = json.load(f)
        
    label_map = stage9["metadata"]["label_map"]
    y_f19 = f19["competency_class"].map(label_map).values
    y_s19 = s19["competency_class"].map(label_map).values
    X_f19_raw = f19[strategy_b].values
    X_s19_raw = s19[strategy_b].values
    
    def get_stage9_models():
        return {
            "Linear": LogisticRegression(max_iter=1000, random_state=SEED),
            "Conservative-RF": RandomForestClassifier(random_state=SEED, max_depth=4, n_estimators=200, min_samples_leaf=10)
        }
        
    def do_stage9_exp(X_train_raw, y_train, X_test_raw, y_test, exp_key):
        # V1
        scaler_v1 = StandardScaler().fit(X_train_raw)
        X_train_v1 = scaler_v1.transform(X_train_raw)
        X_test_v1 = scaler_v1.transform(X_test_raw)
        
        # V2
        scaler_v2_tr = StandardScaler().fit(X_train_raw)
        scaler_v2_te = StandardScaler().fit(X_test_raw)
        X_train_v2 = scaler_v2_tr.transform(X_train_raw)
        X_test_v2 = scaler_v2_te.transform(X_test_raw)
        
        variants = {
            "V1_naive_transfer": (X_train_v1, X_test_v1),
            "V2_within_semester_standardized": (X_train_v2, X_test_v2)
        }
        
        for v_name, (X_tr, X_te) in variants.items():
            models = get_stage9_models()
            for m_name, model in models.items():
                model.fit(X_tr, y_train)
                preds = model.predict(X_te)
                
                point_kappa = cohen_kappa_score(y_test, preds)
                point_f1 = f1_score(y_test, preds, average='macro')
                
                stored_f1 = stage9[exp_key]["results"][v_name][m_name]["point_estimate"]["macro-F1"]
                assert np.allclose(point_f1, stored_f1, atol=1e-12), f"F1 mismatch in stage9 {exp_key} {v_name} {m_name}"
                
                # Bootstrap kappa exactly 1000 times as in stage 9
                np.random.seed(SEED)
                n = len(y_test)
                boot_kappas = []
                for _ in range(1000):
                    indices = np.random.choice(n, n, replace=True)
                    k = cohen_kappa_score(y_test[indices], preds[indices])
                    if not np.isnan(k):
                        boot_kappas.append(k)
                        
                # Add to stage9 dict
                stage9[exp_key]["results"][v_name][m_name]["point_estimate"]["cohen_kappa"] = float(point_kappa)
                stage9[exp_key]["results"][v_name][m_name]["bootstrap"]["cohen_kappa"] = {
                    "mean": float(np.mean(boot_kappas)),
                    "ci_lower_2_5": float(np.percentile(boot_kappas, 2.5)),
                    "ci_upper_97_5": float(np.percentile(boot_kappas, 97.5)),
                    "valid_resamples": len(boot_kappas)
                }

    do_stage9_exp(X_f19_raw, y_f19, X_s19_raw, y_s19, "Exp_A_TrainF19_TestS19")
    do_stage9_exp(X_s19_raw, y_s19, X_f19_raw, y_f19, "Exp_B_TrainS19_TestF19")
    
    with open("results/metrics/stage9_cross_semester.json", "w") as f:
        json.dump(stage9, f, indent=2)

if __name__ == "__main__":
    run_kappa_addendum()
