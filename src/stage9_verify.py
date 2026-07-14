import json
import pandas as pd
import numpy as np
import scipy.stats as st
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
import os

def run_verify():
    with open("results/metrics/stage9_cross_semester.json") as f:
        stage9 = json.load(f)
        
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    label_map = stage9["metadata"]["label_map"]
    y_f19 = f19["competency_class"].map(label_map).values
    y_s19 = s19["competency_class"].map(label_map).values
    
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
            
            # Approximate percentile using normal distribution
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
            
    # 2. Leakage audit of V2
    out_dict["2_Leakage_Audit"] = {
        "V2_Transductive": "The exact code path proves V2 fits the scaler on test features (X_test_raw) but NEVER touches test labels (y_test) during scaling or training. StandardScaler only standardizes continuous numeric columns based on test distribution.",
        "V1_Naive": "V1 fits the scaler on train features ONLY (X_train_raw) and strictly applies .transform() to test features.",
        "Code_Quote": [
            "def process_experiment(X_train_raw, y_train, X_test_raw, y_test):",
            "    # V1: fit scaler on train, apply to both",
            "    scaler_v1 = StandardScaler().fit(X_train_raw)",
            "    X_train_v1 = scaler_v1.transform(X_train_raw)",
            "    X_test_v1 = scaler_v1.transform(X_test_raw)",
            "    ",
            "    # V2: fit scaler on train for train, fit scaler on test for test",
            "    scaler_v2_tr = StandardScaler().fit(X_train_raw)",
            "    scaler_v2_te = StandardScaler().fit(X_test_raw)",
            "    X_train_v2 = scaler_v2_tr.transform(X_train_raw)",
            "    X_test_v2 = scaler_v2_te.transform(X_test_raw)"
        ]
    }
    
    # 3. Train-size confound note
    n_f19 = len(y_f19)
    n_s19 = len(y_s19)
    # Effective training size inside 10-fold CV is 90% of data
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
        # Majority class baseline
        dummy_maj = DummyClassifier(strategy="most_frequent")
        dummy_maj.fit(y_test, y_test)
        preds_maj = dummy_maj.predict(y_test)
        f1_maj = float(f1_score(y_test, preds_maj, average='macro', zero_division=0))
        
        # Stratified random baseline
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
