import json
import pandas as pd
import numpy as np
import os
import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
import shap
import matplotlib.pyplot as plt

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

def analyze_shap_for_semester(df, features, dim_map, sem_name, stage8b_rank, out_dict, local_examples):
    X = df[features].values
    y_raw = df["competency_class"].values
    subject_ids = df["SubjectID"].values
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    # Fit scaler and model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X_scaled, y)
    preds = model.predict(X_scaled)
    
    # LinearExplainer
    # We sample a background dataset (using the training data itself is standard for linear)
    np.random.seed(SEED)
    rng = np.random.RandomState(SEED)
    bg_idx = rng.choice(len(X_scaled), size=min(100, len(X_scaled)), replace=False)
    background = X_scaled[bg_idx]
    explainer = shap.LinearExplainer(model, background)
    shap_values = explainer.shap_values(X_scaled)  # List of arrays [N x F] per class
    
    # Global Importance
    # shap_values shape: (N, F, C) for multiclass logistic regression
    # 1. Mean absolute SHAP over all samples (axis 0) -> shape (F, C)
    # 2. Average across all classes (axis 1) -> shape (F,)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0).mean(axis=1)

    
    # Group by dimension
    dim_importances = {}
    for dim, feats in dim_map.items():
        dim_sum = 0.0
        for f in feats:
            if f in features:
                idx = features.index(f)
                dim_sum += mean_abs_shap[idx]
        dim_importances[dim] = float(dim_sum)
        
    dim_ranking = sorted(dim_importances.keys(), key=lambda d: dim_importances[d], reverse=True)
    
    out_dict[sem_name] = {
        "grouped_dimension_importance": dim_importances,
        "grouped_ranking": dim_ranking,
        "stage8b_standalone_ranking": stage8b_rank,
        "agreement_with_8b": dim_ranking == stage8b_rank,
        "per_feature_importance": {}
    }
    
    # Per-feature importance
    feat_importances = [(f, float(mean_abs_shap[i])) for i, f in enumerate(features)]
    feat_importances.sort(key=lambda x: x[1], reverse=True)
    for f, val in feat_importances:
        out_dict[sem_name]["per_feature_importance"][f] = val
        
    # Misclassified examples (Local)
    misclassified_idx = np.where(y != preds)[0]
    correct_idx = np.where(y == preds)[0]
    
    # Pick a few misclassified and correct students
    picked_indices = list(np.random.choice(misclassified_idx, min(2, len(misclassified_idx)), replace=False)) + \
                     list(np.random.choice(correct_idx, min(2, len(correct_idx)), replace=False))
                     
    local_data = []
    for idx in picked_indices:
        idx = int(idx)
        true_c = int(y[idx])
        pred_c = int(preds[idx])
        true_label = le.inverse_transform([true_c])[0]
        pred_label = le.inverse_transform([pred_c])[0]
        subj = subject_ids[idx]
        
        # We save SHAP values for the predicted class
        # (Though we could save for all, predicted is most intuitive for "why did it predict X?")
        sv_pred = shap_values[idx, :, pred_c]
        
        # Base values shape: (C,)
        base_val = explainer.expected_value[pred_c]
        
        local_data.append({
            "SubjectID": subj,
            "true_class": true_label,
            "predicted_class": pred_label,
            "is_correct": (true_label == pred_label),
            "base_value_for_predicted_class": float(base_val),
            "feature_contributions": {features[i]: float(sv_pred[i]) for i in range(len(features))}
        })
        
    local_examples[sem_name] = local_data
    
    # Generate grouped plot
    plt.figure(figsize=(8, 5))
    bars = plt.bar(dim_importances.keys(), dim_importances.values(), color='skyblue')
    plt.title(f"Dimension-Level (Grouped) SHAP Importance - {sem_name}")
    plt.ylabel("mean(|SHAP value|)")
    plt.tight_layout()
    plt.savefig(f"results/shap/grouped_importance_{sem_name}.png")
    plt.close()

def run_shap():
    strategy_b = get_strategy_b_features()
    dim_map = get_feature_dimensions(strategy_b)
    
    f19 = pd.read_csv("data/processed/f19_features_imputed.csv")
    s19 = pd.read_csv("data/processed/s19_features_imputed.csv")
    
    with open("results/metrics/stage8b_dimension_standalone.json") as f:
        stage8b = json.load(f)
        
    f19_8b = stage8b["F19"]["standalone_ranking"]
    s19_8b = stage8b["S19"]["standalone_ranking"]
    
    out_dict = {
        "metadata": {
            "explainer": "shap.LinearExplainer",
            "aggregation": "mean(|SHAP|) per class, averaged across classes, summed over dimension features.",
            "caveat": "WARNING: Per-feature individual attributions are highly sensitive to collinearity. Stage 8b leave-one-out confirmed redundant signals across features. Grouped dimension importance is the primary robust finding."
        }
    }
    
    local_examples = {}
    
    os.makedirs("results/shap", exist_ok=True)
    
    analyze_shap_for_semester(f19, strategy_b, dim_map, "F19", f19_8b, out_dict, local_examples)
    analyze_shap_for_semester(s19, strategy_b, dim_map, "S19", s19_8b, out_dict, local_examples)
    
    out_dict["local_explanations"] = local_examples
    
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/stage10_shap.json", "w") as f:
        json.dump(out_dict, f, indent=2)
        
    # Append to changelog
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    changelog_append = f"\n### {date_str} — Stage 10 SHAP Dimension Rankings\n"
    for sem in ["F19", "S19"]:
        rank = out_dict[sem]["grouped_ranking"]
        agrees = out_dict[sem]["agreement_with_8b"]
        changelog_append += f"{sem} SHAP Grouped Ranking: {rank}. "
        if agrees:
            changelog_append += "AGREES perfectly with Stage 8b standalone power ranking.\n"
        else:
            changelog_append += "DISAGREES with Stage 8b standalone power ranking.\n"
            
    with open("results/protocol_changelog.md", "r", encoding="utf-8") as f:
        existing_log = f.read()
        
    if changelog_append not in existing_log:
        with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
            f.write(changelog_append)

if __name__ == "__main__":
    run_shap()
