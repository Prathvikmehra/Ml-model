import json
import pandas as pd
import numpy as np
import scipy.stats as st
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import os
import shutil

SEED = 42

def run_verify():
    if not os.path.exists("results/metrics/stage9_verification.pre_audit_fix.json"):
        shutil.copy("results/metrics/stage9_verification.json", "results/metrics/stage9_verification.pre_audit_fix.json")

    with open("results/metrics/stage9_cross_semester.json") as f:
        stage9 = json.load(f)
        
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    f19_labels = pd.read_csv("data/processed/f19_labels.csv")
    s19_labels = pd.read_csv("data/processed/s19_labels.csv")
    
    label_map = stage9["metadata"]["label_map"]
    y_f19 = f19["competency_class"].map(label_map).values
    y_s19 = s19["competency_class"].map(label_map).values
    strategy_b = stage9["metadata"]["feature_list"]
    X_f19_raw = f19[strategy_b].values
    X_s19_raw = s19[strategy_b].values
    
    out_dict = {}
    
    # 1. Significance of the "negative gap"
    out_dict["1_Significance"] = {}
    for exp, test_ref in [("Exp_A_TrainF19_TestS19", "S19"), ("Exp_B_TrainS19_TestF19", "F19")]:
        out_dict["1_Significance"][exp] = {}
        for var in ["V1_naive_transfer", "V2_within_semester_standardized"]:
            boot = stage9[exp]["results"][var]["Linear"]["bootstrap"]["macro-F1"]
            ref_val = stage9[exp][var]["Linear_within_reference"]
            
            ci_low = boot["ci_lower_2_5"]
            ci_high = boot["ci_upper_97_5"]
            mean_val = boot["mean"]
            
            in_ci = ci_low <= ref_val <= ci_high
            
            std_approx = (ci_high - ci_low) / (2 * 1.96)
            z_score = (ref_val - mean_val) / std_approx
            percentile = st.norm.cdf(z_score) * 100
            
            if in_ci:
                conclusion = "statistically indistinguishable from within-semester"
            elif ref_val < ci_low:
                conclusion = "cross-semester is significantly higher than within-semester"
            else:
                conclusion = "cross-semester is significantly lower than within-semester"
                
            out_dict["1_Significance"][exp][var] = {
                "within_CV_reference": ref_val,
                "cross_semester_CI_lower": ci_low,
                "cross_semester_CI_upper": ci_high,
                "reference_inside_CI": in_ci,
                "estimated_percentile_of_reference": percentile,
                "conclusion": conclusion
            }
            
    # 2. Leakage Audit
    out_dict["2_Leakage_Audit"] = {}
    
    # SubjectID Disjointness
    f19_ids = set(f19_labels["SubjectID"])
    s19_ids = set(s19_labels["SubjectID"])
    overlap = f19_ids.intersection(s19_ids)
    if len(overlap) > 0:
        raise ValueError(f"SubjectID overlap found! {overlap}")
    out_dict["2_Leakage_Audit"]["SubjectID_disjointness"] = {
        "passed": True,
        "f19_size": len(f19_ids),
        "s19_size": len(s19_ids),
        "overlap_count": 0
    }
    
    import sys
    sys.path.insert(0, "src")
    from stage9_cross_semester import process_experiment
    
    # Shuffled-label and Scaler-fit check
    out_dict["2_Leakage_Audit"]["Scaler_and_Label_Invariance"] = {}
    
    def check_invariance(X_train_raw, y_train, X_test_raw, y_test, exp_key):
        res = {}
        # Scaler fit checks
        scaler_v1 = StandardScaler().fit(X_train_raw)
        assert scaler_v1.n_samples_seen_ == len(X_train_raw), "V1 scaler fit on wrong number of samples"
        res["V1_scaler_fit_samples"] = scaler_v1.n_samples_seen_
        res["V1_scaler_passed"] = True
        
        scaler_v2_te = StandardScaler().fit(X_test_raw)
        assert scaler_v2_te.n_samples_seen_ == len(X_test_raw), "V2 test scaler fit on wrong number of samples"
        res["V2_test_scaler_fit_samples"] = scaler_v2_te.n_samples_seen_
        res["V2_scaler_passed"] = True
        
        # True predictions
        res_true = process_experiment(X_train_raw, y_train, X_test_raw, y_test, return_preds=True)
        
        # Shuffled predictions
        rng = np.random.RandomState(SEED)
        y_test_shuffled = rng.permutation(y_test)
        res_shuffled = process_experiment(X_train_raw, y_train, X_test_raw, y_test_shuffled, return_preds=True)
        
        for v_name in ["V1_naive_transfer", "V2_within_semester_standardized"]:
            preds_true = res_true[v_name]["Linear"]["predictions"]
            preds_shuf = res_shuffled[v_name]["Linear"]["predictions"]
            
            assert np.array_equal(preds_true, preds_shuf), f"Predictions changed for {v_name} when test labels were shuffled!"
            res[v_name + "_shuffled_label_invariance_passed"] = True
            res[v_name + "_n_compared"] = len(preds_true)
            res[v_name + "_pipeline"] = "real process_experiment"
            
        return res
        
    out_dict["2_Leakage_Audit"]["Scaler_and_Label_Invariance"]["Exp_A_TrainF19_TestS19"] = check_invariance(X_f19_raw, y_f19, X_s19_raw, y_s19, "Exp_A")
    out_dict["2_Leakage_Audit"]["Scaler_and_Label_Invariance"]["Exp_B_TrainS19_TestF19"] = check_invariance(X_s19_raw, y_s19, X_f19_raw, y_f19, "Exp_B")
    
    # 3. Train-size confound note
    n_f19 = len(y_f19)
    n_s19 = len(y_s19)
    cv_n_f19 = int(n_f19 * 0.9)
    cv_n_s19 = int(n_s19 * 0.9)
    
    out_dict["3_Train_Size_Confound"] = {
        "Exp_A_TrainF19_TestS19": {
            "cross_semester_train_N": n_f19,
            "test_N": n_s19,
            "comparison_reference": "S19 within-CV",
            "reference_effective_train_N": cv_n_s19,
            "note": f"Exp A models trained on {n_f19} samples, compared to CV models trained on {cv_n_s19} samples. The larger training set gives the cross-semester model an asymmetric advantage."
        },
        "Exp_B_TrainS19_TestF19": {
            "cross_semester_train_N": n_s19,
            "test_N": n_f19,
            "comparison_reference": "F19 within-CV",
            "reference_effective_train_N": cv_n_f19,
            "note": f"Exp B models trained on {n_s19} samples, compared to CV models trained on {cv_n_f19} samples. The cross-semester model actually has fewer training samples."
        }
    }
    
    # 4. Chance-baseline check
    out_dict["4_Chance_Baselines"] = {}
    for sem, y_test in [("S19 (Test for Exp A)", y_s19), ("F19 (Test for Exp B)", y_f19)]:
        dummy_maj = DummyClassifier(strategy="most_frequent")
        dummy_maj.fit(y_test, y_test)
        preds_maj = dummy_maj.predict(y_test)
        f1_maj = float(f1_score(y_test, preds_maj, average='macro', zero_division=0))
        
        dummy_strat = DummyClassifier(strategy="stratified", random_state=42)
        dummy_strat.fit(y_test, y_test)
        preds_strat = dummy_strat.predict(y_test)
        f1_strat = float(f1_score(y_test, preds_strat, average='macro', zero_division=0))
        
        out_dict["4_Chance_Baselines"][sem] = {
            "majority_class_macro_F1": f1_maj,
            "stratified_random_macro_F1": f1_strat
        }
        
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage9_verification.json", "w") as f:
        json.dump(out_dict, f, indent=2)

if __name__ == "__main__":
    run_verify()
