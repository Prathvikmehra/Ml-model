import streamlit as st
import pandas as pd
import json
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict

st.set_page_config(page_title="Antigravity Research Dashboard", layout="wide")

st.title("Frozen Pipeline Research Dashboard")
st.markdown("This dashboard reads live from the frozen `results/` artifacts. No hardcoded metrics.")

# --- Provenance Tracking ---
provenance = set()

def load_json(path):
    if os.path.exists(path):
        provenance.add(path)
        with open(path) as f:
            return json.load(f)
    return None

def load_csv(path):
    if os.path.exists(path):
        provenance.add(path)
        return pd.read_csv(path)
    return None

def check_image(path):
    if os.path.exists(path):
        provenance.add(path)
        return True
    return False

# --- Data Loading ---
eda = load_json("results/eda/eda_summary.json")
stage6 = load_json("results/metrics/stage6_model_selection.json")
stage9 = load_json("results/metrics/stage9_cross_semester.json")
stage9_verif = load_json("results/metrics/stage9_verification.json")
stage10 = load_json("results/metrics/stage10_shap.json")
stage11 = load_json("results/metrics/stage11_error_analysis.json")

f19_labels = load_csv("data/processed/f19_labels.csv")
s19_labels = load_csv("data/processed/s19_labels.csv")
f19_feat = load_csv("data/processed/f19_features_imputed.csv")
s19_feat = load_csv("data/processed/s19_features_imputed.csv")

# --- Panel 1: Dataset Statistics ---
st.header("1. Dataset Statistics")
col1, col2 = st.columns(2)

def show_stats(col, name, labels_df, eda_dict):
    if labels_df is not None:
        N = len(labels_df)
        events = eda_dict[name]["row_count"]["pandas_count"] if eda_dict else "Unknown"
        bal = labels_df["competency_class"].value_counts().to_dict()
        col.subheader(f"{name} Cohort")
        col.write(f"**N (Subjects):** {N}")
        col.write(f"**Total Events:** {events}")
        col.write(f"**Class Balance:** {bal}")
    else:
        col.error(f"Missing {name} labels")

show_stats(col1, "F19", f19_labels, eda)
show_stats(col2, "S19", s19_labels, eda)
st.caption("Sources: `data/processed/*_labels.csv` | `results/eda/eda_summary.json`")
st.divider()

# --- Panel 2: Model Comparison ---
st.header("2. Model Comparison (Within-Semester CV)")

if not stage6:
    st.error("Missing results/metrics/stage6_model_selection.json")
else:
    st.info(f"Decision: {stage6.get('justification', 'Unknown')}")
    for sem in ["F19", "S19"]:
        st.subheader(f"{sem} (Strategy B)")
        records = []
        for model_name, metrics in stage6["results"][f"{sem}-clf"].items():
            records.append({
                "Model": model_name,
                "macro-F1 (Mean)": metrics.get("macro-F1", {}).get("mean", "N/A"),
                "macro-F1 (Std)": metrics.get("macro-F1", {}).get("std", "N/A")
            })
        st.table(pd.DataFrame(records).set_index("Model"))
st.caption("Source: `results/metrics/stage6_model_selection.json`")
st.divider()

# --- Panel 3 & 4: Per-Student Lookup & Local SHAP ---
st.header("3. Per-Student Lookup & 4. SHAP Explanations")

@st.cache_resource
def compute_cv_predictions(semester):
    df_f = f19_feat if semester == "F19" else s19_feat
    df_l = f19_labels if semester == "F19" else s19_labels
    
    if df_f is None or df_l is None:
        return None, None, None
        
    if not stage6:
        st.error("Missing results/metrics/stage6_model_selection.json")
        return None, None, None
    feats = stage6["feature_list"]
    X = np.array(df_f[feats].values, dtype=float)
    y = np.array(df_f["competency_class"].values, dtype=str)
    
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=1000, random_state=42))
    ])
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(pipe, X, y, cv=cv)
    
    return cv_preds, df_f, feats

sem_choice = st.selectbox("Select Semester for Lookup", ["F19", "S19"])
cv_preds, df_f, feats = compute_cv_predictions(sem_choice)

if df_f is not None:
    subjects = df_f["SubjectID"].unique()
    subj_choice = st.selectbox("Select SubjectID", subjects)
    
    subj_idx = df_f.index[df_f["SubjectID"] == subj_choice][0]
    
    # Predict Live
    pred_class = cv_preds[subj_idx]
    true_class = df_f.iloc[subj_idx]["competency_class"]
    
    # True X-Grade
    lbl_df = f19_labels if sem_choice == "F19" else s19_labels
    true_grade = lbl_df[lbl_df["SubjectID"] == subj_choice]["X-Grade"].values[0]
    
    st.markdown(f"**Predicted Class:** `{pred_class}` *(Held-out prediction (10-fold CV, seed 42): the model that predicted this student never saw them during training.)*")
    st.markdown(f"**True Class:** `{true_class}`")
    st.markdown(f"**True X-Grade:** `{true_grade:.2f}`")
    st.caption(f"Sources: `data/processed/{sem_choice.lower()}_features_imputed.csv` | `data/processed/{sem_choice.lower()}_labels.csv`")
    
    # Local SHAP
    st.subheader("Local SHAP Explanation")
    if not stage10:
        st.error("Missing results/metrics/stage10_shap.json")
    else:
        if sem_choice in stage10.get("local_explanations", {}):
            local_list = stage10["local_explanations"][sem_choice]
            match = [x for x in local_list if x["SubjectID"] == subj_choice]
            if match:
                st.json(match[0])
                st.caption("Source: `results/metrics/stage10_shap.json` (Pre-computed misclassified examples. Note: this is an IN-SAMPLE explanation generated by a model trained and tested on the same full cohort.)")
            else:
                st.write("No pre-computed SHAP available for this specific student in `stage10_shap.json`. Only selected misclassified/correct edge cases were fully exported per Stage 10.")
                
        st.warning(stage10.get("metadata", {}).get("caveat", "WARNING: Collinearity exists. Individual SHAP attributions are sensitive to correlated signals."))

# Global SHAP
st.subheader("Global Dimension-Level SHAP Importance")
col_s1, col_s2 = st.columns(2)
if check_image("results/shap/grouped_importance_F19.png"):
    col_s1.image("results/shap/grouped_importance_F19.png", caption="F19 Dimension SHAP")
if check_image("results/shap/grouped_importance_S19.png"):
    col_s2.image("results/shap/grouped_importance_S19.png", caption="S19 Dimension SHAP")
st.caption("Source: `results/shap/*.png` | `results/metrics/stage10_shap.json`")
st.divider()

# --- Panel 5: Cross-Semester Results ---
st.header("5. Cross-Semester Results")

if not stage9 or not stage9_verif:
    st.error("Missing stage9_cross_semester.json or stage9_verification.json")
else:
    c_a_v1 = stage9_verif.get("1_Significance", {}).get("Exp_A_TrainF19_TestS19", {}).get("V1_naive_transfer", {}).get("conclusion", "N/A")
    c_a_v2 = stage9_verif.get("1_Significance", {}).get("Exp_A_TrainF19_TestS19", {}).get("V2_within_semester_standardized", {}).get("conclusion", "N/A")
    c_b_v1 = stage9_verif.get("1_Significance", {}).get("Exp_B_TrainS19_TestF19", {}).get("V1_naive_transfer", {}).get("conclusion", "N/A")
    c_b_v2 = stage9_verif.get("1_Significance", {}).get("Exp_B_TrainS19_TestF19", {}).get("V2_within_semester_standardized", {}).get("conclusion", "N/A")
    st.info(f"**Exp A (F19->S19)** V1: {c_a_v1} | V2: {c_a_v2}")
    st.info(f"**Exp B (S19->F19)** V1: {c_b_v1} | V2: {c_b_v2}")
    
    expA_v1 = stage9["Exp_A_TrainF19_TestS19"]["results"]["V1_naive_transfer"]["Linear"]
    expA_v2 = stage9["Exp_A_TrainF19_TestS19"]["results"]["V2_within_semester_standardized"]["Linear"]
    
    expB_v1 = stage9["Exp_B_TrainS19_TestF19"]["results"]["V1_naive_transfer"]["Linear"]
    expB_v2 = stage9["Exp_B_TrainS19_TestF19"]["results"]["V2_within_semester_standardized"]["Linear"]
    
    def display_cross(exp_data, title, chance_floor):
        st.subheader(title)
        pe = exp_data["point_estimate"]
        boot = exp_data["bootstrap"]
        
        mf1 = pe['macro-F1']
        cil = boot['macro-F1']['ci_lower_2_5']
        ciu = boot['macro-F1']['ci_upper_97_5']
        
        mf1_str = f"{mf1:.3f}" if isinstance(mf1, float) else str(mf1)
        cil_str = f"{cil:.3f}" if isinstance(cil, float) else str(cil)
        ciu_str = f"{ciu:.3f}" if isinstance(ciu, float) else str(ciu)
        kappa = pe.get('cohen_kappa', 'N/A')
        kappa_str = f"{kappa:.3f}" if isinstance(kappa, float) else str(kappa)
        
        st.write(f"**macro-F1:** {mf1_str} (95% CI: {cil_str} - {ciu_str})")
        st.write(f"**Cohen's Kappa:** {kappa_str}")
        st.write(f"**Chance Floor (Stratified Random):** ~{chance_floor:.3f}")
        
        with st.expander("All metrics"):
            metrics_to_show = ["Accuracy", "macro-Precision", "macro-Recall", "macro-ROC-AUC"]
            for m in metrics_to_show:
                p_val = pe.get(m, "N/A")
                p_str = f"{p_val:.3f}" if isinstance(p_val, float) else str(p_val)
                b_low = boot.get(m, {}).get("ci_lower_2_5", "N/A")
                b_high = boot.get(m, {}).get("ci_upper_97_5", "N/A")
                if isinstance(b_low, float) and isinstance(b_high, float):
                    st.write(f"- **{m}:** {p_str} (95% CI: {b_low:.3f} - {b_high:.3f})")
                else:
                    st.write(f"- **{m}:** {p_str} (95% CI: {b_low} - {b_high})")


    floor_s19 = stage9_verif["4_Chance_Baselines"]["S19 (Test for Exp A)"]["stratified_random_macro_F1"]
    floor_f19 = stage9_verif["4_Chance_Baselines"]["F19 (Test for Exp B)"]["stratified_random_macro_F1"]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Exp A (Train F19 -> Predict S19)")
        display_cross(expA_v1, "V1 (Naive Transfer)", floor_s19)
        display_cross(expA_v2, "V2 (Within-Semester Standardized)", floor_s19)
    with col_b:
        st.markdown("### Exp B (Train S19 -> Predict F19)")
        display_cross(expB_v1, "V1 (Naive Transfer)", floor_f19)
        display_cross(expB_v2, "V2 (Within-Semester Standardized)", floor_f19)

st.caption("Source: `results/metrics/stage9_cross_semester.json` | `results/metrics/stage9_verification.json`")
st.divider()

# --- Panel 6: Error Analysis ---
st.header("6. Error Analysis (Descriptive)")

if not stage11:
    st.error("Missing results/metrics/stage11_error_analysis.json")
else:
    f19_err = stage11["F19"]["error_taxonomy"]
    s19_err = stage11["S19"]["error_taxonomy"]
    
    col_e1, col_e2 = st.columns(2)
    col_e1.metric("F19 Adjacent Errors", f"{f19_err['adjacent_rate']:.1%}")
    col_e1.metric("F19 Severe Errors (Low<->High)", f"{f19_err['severe_rate']:.1%}")
    
    col_e2.metric("S19 Adjacent Errors", f"{s19_err['adjacent_rate']:.1%}")
    col_e2.metric("S19 Severe Errors (Low<->High)", f"{s19_err['severe_rate']:.1%}")
    
    c_img1, c_img2 = st.columns(2)
    if check_image("results/errors/confusion_matrix_F19.png"):
        c_img1.image("results/errors/confusion_matrix_F19.png", caption="F19 Confusion Matrix")
    if check_image("results/errors/confusion_matrix_S19.png"):
        c_img2.image("results/errors/confusion_matrix_S19.png", caption="S19 Confusion Matrix")
        
    st.write(f"**Observation:** {stage11.get('cross_semester_consistency', {}).get('observation', 'Unknown')}")
st.caption("Sources: `results/metrics/stage11_error_analysis.json` | `results/errors/*.png`")
st.divider()

# --- Provenance Footer ---
st.markdown("### Artifact Provenance Footer")
st.markdown("The following frozen artifacts were read live to render this dashboard:")
for p in sorted(list(provenance)):
    st.write(f"- `{p}`")
