"""
train_model.py
==============
Complete training pipeline for the Dry Bean Variety Prediction project.

What this script does (in order):
  1. Loads the original Dry Bean dataset (data/Dry_Bean_Dataset.xlsx).
  2. Removes exact duplicate rows (before splitting, so no duplicate can
     appear in both training and testing).
  3. Optionally takes a reproducible STRATIFIED sample (SAMPLE_SIZE).
  4. Encodes the seven class names with LabelEncoder.
  5. Splits 80% train / 20% test with stratification.
  6. Trains and tunes FIVE classifiers with GridSearchCV (5-fold CV on the
     training set only). Feature scaling lives inside each Pipeline, so the
     scaler is fitted only on training folds -> no data leakage.
  7. Evaluates every tuned model on the held-out test set
     (accuracy, precision, recall, F1 - macro and weighted).
  8. Saves results, confusion matrices, comparison charts and the best
     model (selected by cross-validated macro F1) to results/ and models/.

Run it from the project folder:
    python train_model.py
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # draw charts to files; no window pops up
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# scikit-learn 1.9 deprecates SVC(probability=True) (removed in 1.11). The project
# pins scikit-learn < 1.11 in requirements.txt; this filter only hides that notice.
warnings.filterwarnings("ignore", message=".*probability.*deprecated.*", category=FutureWarning)

# ----------------------------------------------------------------------------
# Settings (change here if your supervisor asks for something different)
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Dry_Bean_Dataset.xlsx")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

RANDOM_STATE = 42          # fixed seed -> results are reproducible
TEST_SIZE = 0.20           # 80:20 train/test split
CV_FOLDS = 5               # folds used for GridSearchCV on training data
SAMPLE_SIZE = None         # None = use full (deduplicated) dataset.
                           # Set to 1000 to use a stratified sample of exactly 1,000 rows.
TARGET_COL = "Class"


# ----------------------------------------------------------------------------
# Step 1-3: load, clean and (optionally) sample the data
# ----------------------------------------------------------------------------
def load_and_clean(path):
    """Load the Excel file and remove exact duplicate rows."""
    df = pd.read_excel(path)
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    missing = int(df.isna().sum().sum())
    print(f"Missing values: {missing}")

    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"Exact duplicates removed: {n_dup}  -> rows now: {len(df)}")
    return df


def take_stratified_sample(df, sample_size, seed):
    """Return a reproducible stratified sample of exactly `sample_size` rows."""
    if sample_size is None:
        return df
    sampled, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df[TARGET_COL],
        random_state=seed,
    )
    print(f"Stratified sample taken: {len(sampled)} rows (seed={seed})")
    return sampled.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Step 4-5: encode target and split
# ----------------------------------------------------------------------------
def prepare_data(df):
    X = df.drop(columns=[TARGET_COL])
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[TARGET_COL])  # class names -> 0..6

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,           # keep the same class proportions in both sets
        random_state=RANDOM_STATE,
    )
    print(f"Train size: {len(X_train)}   Test size: {len(X_test)}")
    return X, X_train, X_test, y_train, y_test, label_encoder


# ----------------------------------------------------------------------------
# Step 6: model definitions (pipelines + small hyperparameter grids)
# Scaler is inside each pipeline where needed -> fitted on training data only.
# Tree-based models do not need scaling, so they skip it.
# ----------------------------------------------------------------------------
def build_models():
    cv_seed = RANDOM_STATE
    return {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=cv_seed)),
            ]),
            "grid": {"clf__C": [0.1, 1, 10]},
        },
        "Decision Tree": {
            "pipeline": Pipeline([
                ("clf", DecisionTreeClassifier(random_state=cv_seed)),
            ]),
            "grid": {"clf__max_depth": [5, 10, 20, None],
                     "clf__min_samples_leaf": [1, 5]},
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("clf", RandomForestClassifier(n_estimators=200, random_state=cv_seed, n_jobs=-1)),
            ]),
            "grid": {"clf__max_depth": [None, 15],
                     "clf__min_samples_leaf": [1, 2]},
        },
        "SVM": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(random_state=cv_seed)),  # probability=True is switched on after tuning
            ]),
            "grid": {"clf__C": [1, 10],
                     "clf__gamma": ["scale", 0.1]},
        },
        "KNN": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            "grid": {"clf__n_neighbors": [3, 5, 7, 9],
                     "clf__weights": ["uniform", "distance"]},
        },
    }


def tune_models(models, X_train, y_train):
    """Run GridSearchCV on the training set only (macro F1 as the score)."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    tuned = {}
    for name, spec in models.items():
        print(f"\nTuning {name} ...")
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["grid"],
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_

        # SVM: probability=True makes predict_proba available for the app.
        # It is switched on only AFTER tuning because it is slow inside CV.
        # predict() is unchanged by this flag, so the tuned predictions stay the same.
        if name == "SVM":
            best.set_params(clf__probability=True)
            best.fit(X_train, y_train)

        tuned[name] = {
            "estimator": best,
            "best_params": search.best_params_,
            "cv_macro_f1": float(search.best_score_),
            "cv_results": pd.DataFrame(search.cv_results_),
        }
        print(f"  best params: {search.best_params_}")
        print(f"  CV macro F1 (training data): {search.best_score_:.4f}")
    return tuned


# ----------------------------------------------------------------------------
# Step 7: evaluation on the held-out test set
# ----------------------------------------------------------------------------
def evaluate(tuned, X_test, y_test, label_encoder):
    class_names = list(label_encoder.classes_)
    rows, reports, cms = [], {}, {}

    for name, info in tuned.items():
        model = info["estimator"]
        y_pred = model.predict(X_test)

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision (macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "Precision (weighted)": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall (macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "Recall (weighted)": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1 (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "F1 (weighted)": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "CV Macro F1 (train)": info["cv_macro_f1"],
            "Best Params": json.dumps(info["best_params"]),
        }
        rows.append(row)

        reports[name] = classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0, digits=4
        )
        cms[name] = confusion_matrix(y_test, y_pred)

    table = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)
    return table, reports, cms


# ----------------------------------------------------------------------------
# Charts and saved results
# ----------------------------------------------------------------------------
def save_confusion_matrices(cms, class_names):
    for name, cm in cms.items():
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False
        )
        ax.set_title(f"Confusion Matrix - {name} (test set)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        fname = name.lower().replace(" ", "_")
        plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{fname}.png"), dpi=150)
        plt.close()


def save_comparison_charts(table):
    """One bar chart per metric group, using the actual test-set values."""
    charts = [
        ("accuracy_comparison.png", "Accuracy Comparison", ["Accuracy"]),
        ("precision_comparison.png", "Precision Comparison", ["Precision (macro)", "Precision (weighted)"]),
        ("recall_comparison.png", "Recall Comparison", ["Recall (macro)", "Recall (weighted)"]),
        ("f1_comparison.png", "F1-score Comparison", ["F1 (macro)", "F1 (weighted)"]),
    ]
    for fname, title, metrics in charts:
        melted = table.melt(id_vars="Model", value_vars=metrics,
                            var_name="Metric", value_name="Score")
        plt.figure(figsize=(10, 5.5))
        ax = sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{title} (test set)")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, fname), dpi=150)
        plt.close()


def save_per_class_f1(tuned, X_test, y_test, class_names):
    """Heatmap of per-class F1 for each model: shows which beans are hard to tell apart."""
    from sklearn.metrics import f1_score as f1
    data = {}
    for name, info in tuned.items():
        y_pred = info["estimator"].predict(X_test)
        data[name] = f1(y_test, y_pred, average=None, labels=range(len(class_names)), zero_division=0)
    df = pd.DataFrame(data, index=class_names).T
    plt.figure(figsize=(11, 4.5))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, linewidths=0.5)
    plt.title("Per-class F1-score by model (test set)")
    plt.xlabel("Bean class")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "per_class_f1_heatmap.png"), dpi=150)
    plt.close()
    df.round(4).to_csv(os.path.join(RESULTS_DIR, "per_class_f1.csv"))


# ----------------------------------------------------------------------------
# Main program
# ----------------------------------------------------------------------------
def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    print("=" * 70)
    print("DRY BEAN VARIETY PREDICTION - TRAINING")
    print("=" * 70)

    df = load_and_clean(DATA_PATH)
    df = take_stratified_sample(df, SAMPLE_SIZE, RANDOM_STATE)
    print("\nClass counts used for training:")
    print(df[TARGET_COL].value_counts().to_string())

    X, X_train, X_test, y_train, y_test, label_encoder = prepare_data(df)
    class_names = list(label_encoder.classes_)
    feature_names = list(X.columns)

    models = build_models()
    tuned = tune_models(models, X_train, y_train)

    print("\nEvaluating on the held-out test set ...")
    table, reports, cms = evaluate(tuned, X_test, y_test, label_encoder)

    # ---- Select best model: highest CV macro F1 on TRAINING data (no test peeking)
    best_name = max(tuned, key=lambda n: (tuned[n]["cv_macro_f1"],
                                          table.set_index("Model").loc[n, "Accuracy"]))
    best_pipeline = tuned[best_name]["estimator"]
    print(f"\nBest model selected (by CV macro F1 on training data): {best_name}")

    # ---- Save results
    table.to_csv(os.path.join(RESULTS_DIR, "model_comparison_table.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "classification_reports.txt"), "w", encoding="utf-8") as f:
        for name in table["Model"]:
            f.write(f"===== {name} =====\n{reports[name]}\n\n")
    for name, cm in cms.items():
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            os.path.join(RESULTS_DIR, f"confusion_matrix_{name.lower().replace(' ', '_')}.csv"))

    save_confusion_matrices(cms, class_names)
    save_comparison_charts(table)
    save_per_class_f1(tuned, X_test, y_test, class_names)

    # ---- Save model artifacts
    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    best_row = table[table["Model"] == best_name].iloc[0]
    info = {
        "best_model": best_name,
        "selection_rule": "highest 5-fold CV macro F1 on training data (accuracy as tie-breaker)",
        "best_params": tuned[best_name]["best_params"],
        "cv_macro_f1_train": round(tuned[best_name]["cv_macro_f1"], 4),
        "test_accuracy": round(float(best_row["Accuracy"]), 4),
        "test_precision_macro": round(float(best_row["Precision (macro)"]), 4),
        "test_recall_macro": round(float(best_row["Recall (macro)"]), 4),
        "test_f1_macro": round(float(best_row["F1 (macro)"]), 4),
        "test_f1_weighted": round(float(best_row["F1 (weighted)"]), 4),
        "classes": class_names,
        "n_features": len(feature_names),
        "n_rows_used": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "sample_size_setting": SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "sklearn_version": __import__("sklearn").__version__,
    }
    with open(os.path.join(MODELS_DIR, "best_model_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # Reload the saved pipeline and check it reproduces the test predictions
    reloaded = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    same = np.array_equal(reloaded.predict(X_test), best_pipeline.predict(X_test))
    print(f"Saved model reloads correctly and matches predictions: {same}")

    # ---- Final console summary
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (test set, sorted by macro F1)")
    print("=" * 70)
    pd.set_option("display.width", 200)
    print(table.drop(columns=["Best Params"]).round(4).to_string(index=False))
    print("\nBest params per model:")
    for name in table["Model"]:
        print(f"  {name}: {tuned[name]['best_params']}")
    print(f"\nHighest accuracy : {table.loc[table['Accuracy'].idxmax(), 'Model']}")
    print(f"Highest precision (macro): {table.loc[table['Precision (macro)'].idxmax(), 'Model']}")
    print(f"Highest macro F1 : {table.loc[table['F1 (macro)'].idxmax(), 'Model']}")
    print(f"Selected for deployment: {best_name}")
    print("\nAll results saved to:", RESULTS_DIR)
    print("Best model saved to  :", os.path.join(MODELS_DIR, "best_model.joblib"))


if __name__ == "__main__":
    main()
