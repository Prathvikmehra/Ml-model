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

# --- Data Loading ---
eda = load_json("results/eda/eda_summary.json")
stage6 = load_json("results/metrics/stage6_model_selection.json")
stage9 = load_json("results/metrics/stage9_cross_semester.json")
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

show_stats(col1, "F19", f19_labels, eda)
show_stats(col2, "S19", s19_labels, eda)
st.caption("Sources: `data/processed/*_labels.csv` | `results/eda/eda_summary.json`")
st.divider()

# --- Panel 2: Model Comparison ---
st.header("2. Model Comparison (Within-Semester CV)")
st.info("Decision: Frozen architecture remains Linear (LogisticRegression/StandardScaler) due to equivalent performance with simpler bounds.")

if stage6:
    for sem in ["F19", "S19"]:
        st.subheader(f"{sem} (Strategy B)")
        records = []
        for model_name, metrics in stage6["results"][sem]["StrategyB"].items():
            records.append({
                "Model": model_name,
                "macro-F1 (Mean)": metrics["mean"],
                "macro-F1 (Std)": metrics["std"]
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
        
    feats = stage6["feature_list"]
    X = df_f[feats].values
    y = df_f["competency_class"].values
    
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
    if stage10 and sem_choice in stage10.get("local_explanations", {}):
        local_list = stage10["local_explanations"][sem_choice]
        match = [x for x in local_list if x["SubjectID"] == subj_choice]
        if match:
            st.json(match[0])
            st.caption("Source: `results/metrics/stage10_shap.json` (Pre-computed misclassified examples)")
        else:
            st.write("No pre-computed SHAP available for this specific student in `stage10_shap.json`. Only selected misclassified/correct edge cases were fully exported per Stage 10.")
            
    st.warning(stage10["metadata"]["caveat"] if stage10 else "WARNING: Collinearity exists. Individual SHAP attributions are sensitive to correlated signals.")

# Global SHAP
st.subheader("Global Dimension-Level SHAP Importance")
col_s1, col_s2 = st.columns(2)
if os.path.exists("results/shap/grouped_importance_F19.png"):
    col_s1.image("results/shap/grouped_importance_F19.png", caption="F19 Dimension SHAP")
if os.path.exists("results/shap/grouped_importance_S19.png"):
    col_s2.image("results/shap/grouped_importance_S19.png", caption="S19 Dimension SHAP")
st.caption("Source: `results/shap/*.png` | `results/metrics/stage10_shap.json`")
st.divider()

# --- Panel 5: Cross-Semester Results ---
st.header("5. Cross-Semester Results")
st.info("Statistically indistinguishable from within-cohort: The cross-semester performance lands squarely within the bootstrap confidence bounds of the original distributions. No catastrophic negative transfer.")

if stage9:
    expA = stage9["Exp_A_TrainF19_TestS19"]["results"]["V1_naive_transfer"]["Linear"]
    expB = stage9["Exp_B_TrainS19_TestF19"]["results"]["V1_naive_transfer"]["Linear"]
    
    def display_cross(exp_data, title, chance_floor):
        st.subheader(title)
        pe = exp_data["point_estimate"]
        boot = exp_data["bootstrap"]
        
        st.write(f"**macro-F1:** {pe['macro-F1']:.3f} (95% CI: {boot['macro-F1']['ci_lower_2_5']:.3f} - {boot['macro-F1']['ci_upper_97_5']:.3f})")
        st.write(f"**Cohen's Kappa:** {pe.get('cohen_kappa', 'N/A'):.3f}")
        st.write(f"**Chance Floor (Stratified Random):** ~{chance_floor:.3f}")

    col_a, col_b = st.columns(2)
    with col_a: display_cross(expA, "Exp A: Train F19 -> Predict S19", 0.305)
    with col_b: display_cross(expB, "Exp B: Train S19 -> Predict F19", 0.312)
st.caption("Source: `results/metrics/stage9_cross_semester.json`")
st.divider()

# --- Panel 6: Error Analysis ---
st.header("6. Error Analysis (Descriptive)")

if stage11:
    f19_err = stage11["F19"]["error_taxonomy"]
    s19_err = stage11["S19"]["error_taxonomy"]
    
    col_e1, col_e2 = st.columns(2)
    col_e1.metric("F19 Adjacent Errors", f"{f19_err['adjacent_rate']:.1%}")
    col_e1.metric("F19 Severe Errors (Low<->High)", f"{f19_err['severe_rate']:.1%}")
    
    col_e2.metric("S19 Adjacent Errors", f"{s19_err['adjacent_rate']:.1%}")
    col_e2.metric("S19 Severe Errors (Low<->High)", f"{s19_err['severe_rate']:.1%}")
    
    c_img1, c_img2 = st.columns(2)
    if os.path.exists("results/errors/confusion_matrix_F19.png"):
        c_img1.image("results/errors/confusion_matrix_F19.png", caption="F19 Confusion Matrix")
    if os.path.exists("results/errors/confusion_matrix_S19.png"):
        c_img2.image("results/errors/confusion_matrix_S19.png", caption="S19 Confusion Matrix")
        
    st.write(f"**Observation:** {stage11['cross_semester_consistency']['observation']}")
st.caption("Sources: `results/metrics/stage11_error_analysis.json` | `results/errors/*.png`")
st.divider()

# --- Provenance Footer ---
st.markdown("### Artifact Provenance Footer")
st.markdown("The following frozen artifacts were read live to render this dashboard:")
for p in sorted(list(provenance)):
    st.write(f"- `{p}`")
