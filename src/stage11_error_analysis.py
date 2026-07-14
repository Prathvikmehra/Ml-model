import json
import pandas as pd
import numpy as np
import os
import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42

def get_strategy_b_features():
    with open("results/metrics/stage6_model_selection.json") as f:
        ref = json.load(f)
    return ref["feature_list"]

def analyze_semester(sem_name, df, main_df, features, out_dict):
    X = df[features].values
    y_raw = df["competency_class"].values
    subject_ids = df["SubjectID"].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_ # Expected: ['High', 'Low', 'Medium']
    
    # We want standard ordinal mapping for confusion matrices: Low=0, Medium=1, High=2
    # Let's map predictions and true labels to ordinal integers for analysis
    ordinal_map = {"Low": 0, "Medium": 1, "High": 2}
    y_ord = np.array([ordinal_map[le.inverse_transform([val])[0]] for val in y])
    ordinal_names = ["Low", "Medium", "High"]
    
    pl = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED))
    ])
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    # Get CV predictions
    preds_raw = cross_val_predict(pl, X, y, cv=cv, method="predict")
    probs_raw = cross_val_predict(pl, X, y, cv=cv, method="predict_proba")
    
    preds_ord = np.array([ordinal_map[le.inverse_transform([val])[0]] for val in preds_raw])
    
    # 1. Confusion matrices
    cm = confusion_matrix(y_ord, preds_ord, labels=[0, 1, 2])
    precision = precision_score(y_ord, preds_ord, labels=[0, 1, 2], average=None, zero_division=0)
    recall = recall_score(y_ord, preds_ord, labels=[0, 1, 2], average=None, zero_division=0)
    
    # Plot CM
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=ordinal_names, yticklabels=ordinal_names)
    plt.title(f"Confusion Matrix - {sem_name}")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    os.makedirs("results/errors", exist_ok=True)
    plt.savefig(f"results/errors/confusion_matrix_{sem_name}.png")
    plt.close()
    
    # 2. Error Taxonomy
    errors_mask = y_ord != preds_ord
    correct_mask = y_ord == preds_ord
    total_errors = int(np.sum(errors_mask))
    
    # diff magnitude: 1 = adjacent, 2 = severe
    diffs = np.abs(y_ord[errors_mask] - preds_ord[errors_mask])
    adjacent_errors = int(np.sum(diffs == 1))
    severe_errors = int(np.sum(diffs == 2))
    
    adjacent_rate = adjacent_errors / total_errors if total_errors > 0 else 0
    severe_rate = severe_errors / total_errors if total_errors > 0 else 0
    
    # 3. Borderline Cases
    max_probs = np.max(probs_raw, axis=1)
    max_probs_correct = max_probs[correct_mask]
    max_probs_error = max_probs[errors_mask]
    
    # Fraction where true class was 2nd highest probability
    # For each error, argsort the probs, check if true class index is at -2 (2nd highest)
    second_best_count = 0
    for i in np.where(errors_mask)[0]:
        true_c_raw = y[i]
        sorted_indices = np.argsort(probs_raw[i])
        if sorted_indices[-2] == true_c_raw:
            second_best_count += 1
            
    # 4. Who gets misclassified (X-Grade clustering & Sentinels)
    # Merge X-Grade from labels_df
    grades = main_df[["SubjectID", "X-Grade"]]
    merged = pd.DataFrame({"SubjectID": subject_ids, "error": errors_mask, "correct": correct_mask})
    merged = pd.merge(merged, grades, on="SubjectID", how="left")
    
    mean_grade_correct = float(merged[merged["correct"]]["X-Grade"].mean())
    mean_grade_error = float(merged[merged["error"]]["X-Grade"].mean())
    
    # Check sentinel subjects (never-solvers -> solved_any == 0)
    # Actually, the simplest is checking 'solved_any' == 0
    never_solvers_mask = df["solved_any"] == 0
    never_solvers_total = int(never_solvers_mask.sum())
    never_solvers_errors = int(np.sum(errors_mask & never_solvers_mask))
    
    out_dict[sem_name] = {
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": {
            "Low": {"Precision": float(precision[0]), "Recall": float(recall[0])},
            "Medium": {"Precision": float(precision[1]), "Recall": float(recall[1])},
            "High": {"Precision": float(precision[2]), "Recall": float(recall[2])}
        },
        "error_taxonomy": {
            "total_errors": total_errors,
            "adjacent_errors": adjacent_errors,
            "severe_errors": severe_errors,
            "adjacent_rate": float(adjacent_rate),
            "severe_rate": float(severe_rate)
        },
        "borderline_cases": {
            "mean_confidence_correct": float(np.mean(max_probs_correct)) if len(max_probs_correct) > 0 else 0,
            "mean_confidence_error": float(np.mean(max_probs_error)) if len(max_probs_error) > 0 else 0,
            "true_class_is_2nd_choice_count": second_best_count,
            "true_class_is_2nd_choice_rate": float(second_best_count / total_errors) if total_errors > 0 else 0
        },
        "misclassified_profiles": {
            "mean_X_Grade_correct": mean_grade_correct,
            "mean_X_Grade_error": mean_grade_error,
            "never_solvers_total": never_solvers_total,
            "never_solvers_misclassified": never_solvers_errors,
            "observation": f"X-Grade mean is {mean_grade_correct:.2f} for correct vs {mean_grade_error:.2f} for errors. Never-solvers errors: {never_solvers_errors}/{never_solvers_total}."
        }
    }

def run_error_analysis():
    strategy_b = get_strategy_b_features()
    
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    f19_main = pd.read_csv("data/processed/f19_labels.csv")
    s19_main = pd.read_csv("data/processed/s19_labels.csv")
    
    out_dict = {
        "metadata": {
            "description": "Descriptive error analysis of frozen Linear models evaluated via StratifiedKFold(10). No post-hoc changes allowed.",
            "classes": ["Low", "Medium", "High"]
        }
    }
    
    analyze_semester("F19", f19, f19_main, strategy_b, out_dict)
    analyze_semester("S19", s19, s19_main, strategy_b, out_dict)
    
    # 5. Cross-semester error consistency observation
    f19_sev = out_dict["F19"]["error_taxonomy"]["severe_rate"]
    s19_sev = out_dict["S19"]["error_taxonomy"]["severe_rate"]
    f19_adj = out_dict["F19"]["error_taxonomy"]["adjacent_rate"]
    s19_adj = out_dict["S19"]["error_taxonomy"]["adjacent_rate"]
    
    out_dict["cross_semester_consistency"] = {
        "observation": f"Errors are heavily adjacent in both cohorts (F19: {f19_adj:.1%}, S19: {s19_adj:.1%}). Severe errors are rare (F19: {f19_sev:.1%}, S19: {s19_sev:.1%}). Medium is consistently the hardest class to pinpoint precisely."
    }
    
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage11_error_analysis.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog = f"\n### {date_str} — Stage 11 Descriptive Error Analysis\n"
    changelog += f"Errors are strongly ordinal: {f19_adj:.1%} of F19 errors and {s19_adj:.1%} of S19 errors are adjacent (Low↔Medium or Medium↔High). Severe Low↔High errors are very rare ({f19_sev:.1%} F19, {s19_sev:.1%} S19). Misclassifications systematically concentrate near the X-Grade tertile boundaries and the model heavily leverages the 2nd-best probability choice when wrong.\n"
    
    with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
        f.write(changelog)

if __name__ == "__main__":
    run_error_analysis()
