import pandas as pd
import numpy as np
import json
import os
import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import warnings
import sklearn

SEED = 42

def get_strategy_b_features():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    return ref["feature_list"]
    
def get_within_semester_references():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    f19_ref = ref["results"]["F19-clf"]["Linear"]["macro-F1"]["mean"]
    s19_ref = ref["results"]["S19-clf"]["Linear"]["macro-F1"]["mean"]
    return {"F19": f19_ref, "S19": s19_ref}

def calc_metrics(y_true, y_pred, y_proba):
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "macro-Precision": float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        "macro-Recall": float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        "macro-F1": float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    }
    
    classes = [0, 1, 2]
    # Check if all classes are present in y_true
    if len(np.unique(y_true)) < 3:
        metrics["macro-ROC-AUC"] = np.nan
    else:
        try:
            y_bin = label_binarize(y_true, classes=classes)
            metrics["macro-ROC-AUC"] = float(roc_auc_score(y_bin, y_proba, average='macro', multi_class='ovr'))
        except ValueError:
            metrics["macro-ROC-AUC"] = np.nan
            
    return metrics

def run_bootstrap(y_true, y_pred, y_proba, n_iterations=1000):
    np.random.seed(SEED)
    n = len(y_true)
    
    boot_metrics = {"Accuracy": [], "macro-Precision": [], "macro-Recall": [], "macro-F1": [], "macro-ROC-AUC": []}
    
    for _ in range(n_iterations):
        indices = np.random.choice(n, n, replace=True)
        y_t = y_true[indices]
        y_p = y_pred[indices]
        y_prob = y_proba[indices]
        
        m = calc_metrics(y_t, y_p, y_prob)
        for k in boot_metrics:
            if not np.isnan(m[k]):
                boot_metrics[k].append(m[k])
                
    res = {}
    flags = {}
    for k in boot_metrics:
        vals = boot_metrics[k]
        valid_count = len(vals)
        invalid_count = n_iterations - valid_count
        
        if valid_count > 0:
            res[k] = {
                "mean": float(np.mean(vals)),
                "ci_lower_2_5": float(np.percentile(vals, 2.5)),
                "ci_upper_97_5": float(np.percentile(vals, 97.5)),
                "valid_resamples": valid_count
            }
        else:
            res[k] = {
                "mean": None,
                "ci_lower_2_5": None,
                "ci_upper_97_5": None,
                "valid_resamples": 0
            }
            
        if invalid_count / n_iterations > 0.05:
            flags[k] = f"WARNING: >5% invalid resamples ({invalid_count}/{n_iterations})"
            
    return res, flags

def get_models():
    return {
        "Linear": LogisticRegression(max_iter=1000, random_state=SEED),
        "Conservative-RF": RandomForestClassifier(random_state=SEED, max_depth=4, n_estimators=200, min_samples_leaf=10)
    }

def process_experiment(X_train_raw, y_train, X_test_raw, y_test, return_preds=False):
    # V1: fit scaler on train, apply to both
    scaler_v1 = StandardScaler().fit(X_train_raw)
    X_train_v1 = scaler_v1.transform(X_train_raw)
    X_test_v1 = scaler_v1.transform(X_test_raw)
    
    # V2: fit scaler on train for train, fit scaler on test for test
    scaler_v2_tr = StandardScaler().fit(X_train_raw)
    scaler_v2_te = StandardScaler().fit(X_test_raw)
    X_train_v2 = scaler_v2_tr.transform(X_train_raw)
    X_test_v2 = scaler_v2_te.transform(X_test_raw)
    
    variants = {
        "V1_naive_transfer": (X_train_v1, X_test_v1),
        "V2_within_semester_standardized": (X_train_v2, X_test_v2)
    }
    
    exp_results = {}
    
    for v_name, (X_tr, X_te) in variants.items():
        exp_results[v_name] = {}
        models = get_models()
        for m_name, model in models.items():
            model.fit(X_tr, y_train)
            preds = model.predict(X_te)
            probas = model.predict_proba(X_te)
            
            point_metrics = calc_metrics(y_test, preds, probas)
            boot_res, flags = run_bootstrap(y_test, preds, probas)
            
            exp_results[v_name][m_name] = {
                "point_estimate": point_metrics,
                "bootstrap": boot_res,
                "bootstrap_flags": flags
            }
            if return_preds:
                exp_results[v_name][m_name]["predictions"] = preds
            
    return exp_results

def run_stage9():
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    strategy_b = get_strategy_b_features()
    within_refs = get_within_semester_references()
    
    label_map = {"Low": 0, "Medium": 1, "High": 2}
    print("MANDATORY label mapping:", label_map)
    
    f19["label"] = f19["competency_class"].map(label_map)
    s19["label"] = s19["competency_class"].map(label_map)
    
    if f19["label"].isna().any() or s19["label"].isna().any():
        raise ValueError("Unmapped classes found!")
        
    f19_classes = set(f19["label"].unique())
    s19_classes = set(s19["label"].unique())
    
    if f19_classes != {0, 1, 2}:
        raise ValueError(f"F19 missing classes, found {f19_classes}")
    if s19_classes != {0, 1, 2}:
        raise ValueError(f"S19 missing classes, found {s19_classes}")
        
    X_f19 = f19[strategy_b].values
    y_f19 = f19["label"].values
    
    X_s19 = s19[strategy_b].values
    y_s19 = s19["label"].values
    
    out_dict = {
        "metadata": {
            "seed": SEED,
            "feature_list": strategy_b,
            "label_map": label_map,
            "library_versions": {
                "sklearn": sklearn.__version__,
                "numpy": np.__version__
            }
        },
        "Exp_A_TrainF19_TestS19": {},
        "Exp_B_TrainS19_TestF19": {}
    }
    
    # Exp A
    res_A = process_experiment(X_f19, y_f19, X_s19, y_s19)
    out_dict["Exp_A_TrainF19_TestS19"]["results"] = res_A
    
    # Gap Exp A: reference is S19 predicting S19
    for v_name in res_A:
        out_dict["Exp_A_TrainF19_TestS19"][v_name] = {}
        for m_name in res_A[v_name]:
            cross_score = res_A[v_name][m_name]["point_estimate"]["macro-F1"]
            ref_score = within_refs["S19"] if m_name == "Linear" else None
            # We don't have a rigid S19 RF CV reference from stage 6, but we can compute the gap for Linear
            gap = ref_score - cross_score if ref_score is not None else None
            out_dict["Exp_A_TrainF19_TestS19"][v_name][f"{m_name}_generalization_gap"] = gap
            out_dict["Exp_A_TrainF19_TestS19"][v_name][f"{m_name}_within_reference"] = ref_score
            
    # Exp B
    res_B = process_experiment(X_s19, y_s19, X_f19, y_f19)
    out_dict["Exp_B_TrainS19_TestF19"]["results"] = res_B
    
    # Gap Exp B: reference is F19 predicting F19
    for v_name in res_B:
        out_dict["Exp_B_TrainS19_TestF19"][v_name] = {}
        for m_name in res_B[v_name]:
            cross_score = res_B[v_name][m_name]["point_estimate"]["macro-F1"]
            ref_score = within_refs["F19"] if m_name == "Linear" else None
            gap = ref_score - cross_score if ref_score is not None else None
            out_dict["Exp_B_TrainS19_TestF19"][v_name][f"{m_name}_generalization_gap"] = gap
            out_dict["Exp_B_TrainS19_TestF19"][v_name][f"{m_name}_within_reference"] = ref_score
            
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage9_cross_semester.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    # Append to changelog
    def fmt_ci(boot_res):
        m = boot_res["macro-F1"]
        return f"{m['mean']:.3f} (95% CI: {m['ci_lower_2_5']:.3f}-{m['ci_upper_97_5']:.3f})"
        
    a_v1_pt = res_A["V1_naive_transfer"]["Linear"]["point_estimate"]["macro-F1"]
    a_v1_ci = fmt_ci(res_A["V1_naive_transfer"]["Linear"]["bootstrap"])
    a_v1_gap = out_dict["Exp_A_TrainF19_TestS19"]["V1_naive_transfer"]["Linear_generalization_gap"]
    
    a_v2_pt = res_A["V2_within_semester_standardized"]["Linear"]["point_estimate"]["macro-F1"]
    a_v2_ci = fmt_ci(res_A["V2_within_semester_standardized"]["Linear"]["bootstrap"])
    a_v2_gap = out_dict["Exp_A_TrainF19_TestS19"]["V2_within_semester_standardized"]["Linear_generalization_gap"]
    
    b_v1_pt = res_B["V1_naive_transfer"]["Linear"]["point_estimate"]["macro-F1"]
    b_v1_ci = fmt_ci(res_B["V1_naive_transfer"]["Linear"]["bootstrap"])
    b_v1_gap = out_dict["Exp_B_TrainS19_TestF19"]["V1_naive_transfer"]["Linear_generalization_gap"]
    
    b_v2_pt = res_B["V2_within_semester_standardized"]["Linear"]["point_estimate"]["macro-F1"]
    b_v2_ci = fmt_ci(res_B["V2_within_semester_standardized"]["Linear"]["bootstrap"])
    b_v2_gap = out_dict["Exp_B_TrainS19_TestF19"]["V2_within_semester_standardized"]["Linear_generalization_gap"]
    
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog_append = f"\n### {date_str} — Stage 9 Cross-Semester Headline Results\n"
    changelog_append += f"Exp A (Train F19, Predict S19) Linear V1 macro-F1: {a_v1_pt:.3f} | Boot: {a_v1_ci} | Gap vs S19-CV: {a_v1_gap:.3f}\n"
    changelog_append += f"Exp A (Train F19, Predict S19) Linear V2 macro-F1: {a_v2_pt:.3f} | Boot: {a_v2_ci} | Gap vs S19-CV: {a_v2_gap:.3f}\n"
    changelog_append += f"Exp B (Train S19, Predict F19) Linear V1 macro-F1: {b_v1_pt:.3f} | Boot: {b_v1_ci} | Gap vs F19-CV: {b_v1_gap:.3f}\n"
    changelog_append += f"Exp B (Train S19, Predict F19) Linear V2 macro-F1: {b_v2_pt:.3f} | Boot: {b_v2_ci} | Gap vs F19-CV: {b_v2_gap:.3f}\n"
    
    with open("results/protocol_changelog.md", "r", encoding="utf-8") as f:
        existing_log = f.read()
    
    if changelog_append not in existing_log:
        with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
            f.write(changelog_append)
        
if __name__ == "__main__":
    run_stage9()
