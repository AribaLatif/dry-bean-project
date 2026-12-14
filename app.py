"""
app.py - Dry Bean Variety Prediction System (Streamlit web application)
========================================================================
Run from the project folder with:
    streamlit run app.py

Sections
  * Home               - project introduction, dataset info, objectives
  * Dataset Explorer   - preview, statistics, class distribution, feature analysis
  * Model Comparison   - all five models, metrics, confusion matrices, best model
  * Prediction System  - enter 16 bean measurements and get a real prediction

The prediction section loads the trained pipeline saved by train_model.py
(models/best_model.joblib). No prediction in this app is hard-coded.
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ----------------------------------------------------------------------------
# Paths (relative to this file, so the app works from any working folder)
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Dry_Bean_Dataset.xlsx")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_names.json")
INFO_PATH = os.path.join(BASE_DIR, "models", "best_model_info.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TARGET = "Class"

st.set_page_config(
    page_title="Dry Bean Variety Prediction System",
    page_icon="🫘",
    layout="wide",
)


# ----------------------------------------------------------------------------
# Cached loaders (files are read once and reused between interactions)
# ----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    return pd.read_excel(DATA_PATH)


@st.cache_resource
def load_model_bundle():
    """Load the saved pipeline, label encoder and feature order."""
    pipeline = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    with open(FEATURES_PATH) as f:
        feature_names = json.load(f)
    return pipeline, label_encoder, feature_names


@st.cache_data
def load_model_info():
    with open(INFO_PATH) as f:
        return json.load(f)


@st.cache_data
def load_comparison_table():
    return pd.read_csv(os.path.join(RESULTS_DIR, "model_comparison_table.csv"))


def show_result_image(filename, caption=None):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.warning(f"Chart not found: {filename}. Run train_model.py to create it.")


# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
st.sidebar.title("🫘 Dry Bean Prediction")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Dataset Explorer", "Model Comparison", "Prediction System"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Student: Ariba Latif  \nRegistration No: FA24-BBD-095")


# ============================================================================
# HOME
# ============================================================================
if page == "Home":
    st.title("Dry Bean Variety Prediction System")
    st.subheader("Predicting the variety of dry beans from their shape measurements")

    st.markdown(
        """
This project uses **machine learning** to identify which of **seven registered dry bean
varieties** a bean belongs to. The model learns from 16 measurements that are calculated
from a camera image of each bean, such as its area, perimeter and shape indices.
"""
    )

    st.markdown("### Project objectives")
    st.markdown(
        """
- Understand and clean the Dry Bean dataset.
- Train and fairly compare **five classification models**: Logistic Regression, Decision Tree,
  Random Forest, Support Vector Machine (SVM) and K-Nearest Neighbours (KNN).
- Evaluate every model on the same held-out test set using accuracy, precision, recall and F1-score.
- Save the best model and use it to make real predictions from user input.
"""
    )

    st.markdown("### Dataset information")
    try:
        df = load_dataset()
        n_dup = int(df.duplicated().sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Original rows", f"{len(df):,}")
        c2.metric("Features", df.shape[1] - 1)
        c3.metric("Classes", df[TARGET].nunique())
        c4.metric("Missing values", int(df.isna().sum().sum()))
        st.markdown(
            f"""
- **Name:** Dry Bean Dataset
- **Developed by:** Murat Koklu and Ilker Ali Ozkan, Selcuk University, Turkey
- **Source:** https://www.muratkoklu.com/datasets/ (also on the UCI Machine Learning Repository)
- **Data type:** structured, fully numerical (the class label is the only categorical column)
- **Exact duplicate rows:** {n_dup} (removed before training)
"""
        )
    except Exception as e:  # keep the home page usable even if the file is missing
        st.error(f"Could not read the dataset: {e}")

    st.markdown("### What is classification?")
    st.markdown(
        """
**Classification** means predicting a category. Here the category is the bean variety, and there
are seven of them: **BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER and SIRA**. This is a
**multiclass** problem because each bean belongs to exactly one of seven classes.
"""
    )

    st.markdown("### Citation")
    st.info(
        "Koklu, M. and Ozkan, I.A. (2020). Multiclass Classification of Dry Beans Using Computer "
        "Vision and Machine Learning Techniques. *Computers and Electronics in Agriculture*, 174, 105507. "
        "DOI: 10.1016/j.compag.2020.105507"
    )


# ============================================================================
# DATASET EXPLORER
# ============================================================================
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    df = load_dataset()

    st.markdown("### Dataset preview")
    n_preview = st.slider("Number of rows to preview", 5, 50, 10)
    st.dataframe(df.head(n_preview), width="stretch")

    st.markdown("### Dataset statistics")
    st.write(f"Shape: **{df.shape[0]:,} rows × {df.shape[1]} columns**")
    st.dataframe(df.describe().T.round(4), width="stretch")

    st.markdown("### Class distribution")
    counts = df[TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, f"{v:,}", ha="center", fontsize=9)
    ax.set_xlabel("Bean class")
    ax.set_ylabel("Number of samples")
    ax.set_title("Samples per bean variety")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "The classes are imbalanced: DERMASON is the largest class and BOMBAY the smallest. "
        "This is why macro-averaged scores are reported in the comparison."
    )

    st.markdown("### Feature analysis")
    feature_cols = [c for c in df.columns if c != TARGET]
    chosen = st.selectbox("Choose a feature to examine", feature_cols)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(data=df, x=chosen, hue=TARGET, bins=40, element="step", ax=ax, palette="tab10")
    ax.set_title(f"Distribution of {chosen} by bean class")
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Show correlation heatmap of all features"):
        show_result_image("correlation_heatmap.png", "Correlation between the 16 features")
    with st.expander("Show feature distributions (all 16)"):
        show_result_image("feature_distributions.png", "Histogram of every feature")


# ============================================================================
# MODEL COMPARISON
# ============================================================================
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.caption(
        "All numbers come from evaluating each tuned model on the same held-out test set "
        "(20% of the data, stratified). Results were produced by train_model.py."
    )

    table = load_comparison_table()
    info = load_model_info()
    best = info["best_model"]

    st.success(
        f"**Best model: {best}** - chosen by highest 5-fold cross-validated macro F1 on the "
        f"training data. Test accuracy {info['test_accuracy']:.4f}, "
        f"test macro F1 {info['test_f1_macro']:.4f}."
    )

    st.markdown("### Results table (test set)")
    display_cols = [c for c in table.columns if c not in ("Best Params",)]

    def highlight_best(row):
        return ["background-color: #d4edda; font-weight: bold" if row["Model"] == best else "" for _ in row]

    st.dataframe(
        table[display_cols].style.apply(highlight_best, axis=1).format(
            {c: "{:.4f}" for c in display_cols if c != "Model"}),
        width="stretch",
    )

    st.markdown("### Accuracy comparison")
    show_result_image("accuracy_comparison.png")

    st.markdown("### Precision, recall and F1-score comparison")
    show_result_image("precision_comparison.png")
    show_result_image("recall_comparison.png")
    show_result_image("f1_comparison.png")

    st.markdown("### Per-class F1-score")
    show_result_image("per_class_f1_heatmap.png")

    st.markdown("### Confusion matrices")
    model_choice = st.selectbox("Choose a model", table["Model"].tolist(),
                                index=table["Model"].tolist().index(best))
    file_key = model_choice.lower().replace(" ", "_")
    show_result_image(f"confusion_matrix_{file_key}.png")

    with st.expander("Classification report (precision, recall, F1 per class)"):
        report_path = os.path.join(RESULTS_DIR, "classification_reports.txt")
        if os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as f:
                text = f.read()
            # Show only the chosen model's section
            start = text.find(f"===== {model_choice} =====")
            if start != -1:
                end = text.find("=====", start + 10)
                section = text[start: end if end != -1 else None].strip()
                st.code(section, language="text")
        else:
            st.warning("classification_reports.txt not found.")

    st.markdown("### Why this model was selected")
    st.write(
        f"{best} had the highest cross-validated macro F1 on training data "
        f"({info['cv_macro_f1_train']:.4f}). Macro F1 gives every bean variety equal weight, "
        "so it is a fair choice for imbalanced classes. The selected settings were "
        f"`{json.dumps(info['best_params'])}`."
    )


# ============================================================================
# PREDICTION SYSTEM
# ============================================================================
elif page == "Prediction System":
    st.title("Prediction System")
    st.write(
        "Enter the 16 measurements of a bean, then press **Predict**. The saved best model "
        "(`models/best_model.joblib`) will predict its variety and show how confident it is."
    )

    try:
        pipeline, label_encoder, feature_names = load_model_bundle()
    except Exception as e:
        st.error(f"Could not load the saved model: {e}. Run train_model.py first.")
        st.stop()

    df = load_dataset()
    feature_df = df[feature_names]

    # A real bean from the dataset is used as the starting point (not a made-up example)
    if st.button("Fill in with a random real bean from the dataset"):
        row = df.sample(1, random_state=int(np.random.randint(0, 10_000))).iloc[0]
        for f in feature_names:
            st.session_state[f"in_{f}"] = float(row[f])
        st.session_state["actual_class"] = row[TARGET]

    st.markdown("### Enter bean measurements")
    values = {}
    cols = st.columns(4)
    for i, feat in enumerate(feature_names):
        lo = float(feature_df[feat].min())
        hi = float(feature_df[feat].max())
        key = f"in_{feat}"
        # Set a starting value once (median, or a loaded real bean); the widget reads it from session state
        if key not in st.session_state:
            st.session_state[key] = float(feature_df[feat].median())
        st.session_state[key] = min(max(float(st.session_state[key]), lo), hi)
        is_int = feat in ("Area", "ConvexArea")
        with cols[i % 4]:
            if is_int:
                values[feat] = st.number_input(
                    feat, min_value=int(lo), max_value=int(hi) + 1,
                    step=1, key=key, help=f"Dataset range: {lo:,.0f} to {hi:,.0f}")
            else:
                values[feat] = st.number_input(
                    feat, min_value=lo, max_value=hi,
                    format="%.6f", key=key, help=f"Dataset range: {lo:.4g} to {hi:.4g}")

    if st.button("Predict", type="primary"):
        # Build a one-row table in the same column order the model was trained with
        input_df = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)

        pred_code = pipeline.predict(input_df)[0]
        predicted_class = label_encoder.inverse_transform([pred_code])[0]

        st.markdown("---")
        st.markdown("### Prediction result")
        st.success(f"## Predicted bean variety: **{predicted_class}**")

        if "actual_class" in st.session_state:
            st.caption(f"The bean you loaded from the dataset is labelled **{st.session_state['actual_class']}**.")

        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(input_df)[0]
            prob_df = pd.DataFrame({
                "Variety": label_encoder.classes_,
                "Probability": probs,
            }).sort_values("Probability", ascending=False).reset_index(drop=True)

            st.markdown("#### Prediction probabilities")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.barplot(data=prob_df, x="Probability", y="Variety", hue="Variety",
                        palette="viridis", legend=False, ax=ax)
            ax.set_xlim(0, 1)
            for c in ax.containers:
                ax.bar_label(c, fmt="%.3f", padding=3, fontsize=8)
            ax.set_title("Probability for each bean variety")
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(prob_df.style.format({"Probability": "{:.4f}"}), width="stretch")
        else:
            st.info("The selected model does not provide probabilities.")

        with st.expander("Input values sent to the model"):
            st.dataframe(input_df.T.rename(columns={0: "value"}), width="stretch")
