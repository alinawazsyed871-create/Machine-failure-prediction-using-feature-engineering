from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"
DATA_PATH = DATA_DIR / "ai4i2020.csv"

TARGET = "Machine failure"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
MIN_FAILURE_PRECISION = 0.80
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

for directory in (DATA_DIR, RESULTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. DATA LOADING AND REPRODUCIBILITY
# ============================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}\n\n"
            "Place ai4i2020.csv inside the project's data folder."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("The target must contain only 0 and 1.")
    if df[TARGET].nunique() != 2:
        raise ValueError("Both target classes must be present.")

    print("\nDataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index())
    print(f"\nOverall failure rate: {df[TARGET].mean():.4f}")
    return df


def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def engineer_features(df):
    df = df.copy()
    required_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Torque [Nm]",
        "Rotational speed [rpm]",
        "Tool wear [min]",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Temperature difference [K]"] = (
        df["Process temperature [K]"] - df["Air temperature [K]"]
    )
    df["Mechanical power [W]"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
        * (2 * np.pi / 60)
    )
    df["Wear torque interaction"] = (
        df["Tool wear [min]"] * df["Torque [Nm]"]
    )
    return df


# ============================================================
# 4. FEATURE PREPARATION AND PREPROCESSING
# ============================================================

def prepare_features(df):
    df = engineer_features(df)
    y = df[TARGET].astype(int)

    # Drop target, identifiers, and failure-mode labels that could leak
    # information about the target into the model.
    columns_to_drop = [
        TARGET, "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]
    X = df.drop(columns=columns_to_drop, errors="ignore").copy()

    categorical_features = ["Type"] if "Type" in X.columns else []
    for col in X.columns:
        if col not in categorical_features:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    numeric_features = [
        col for col in X.columns if col not in categorical_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers = [("numeric", numeric_pipeline, numeric_features)]
    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    print(f"\nNumber of input features: {X.shape[1]}")
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    return X, y, preprocessor


# ============================================================
# 5. MODEL DEFINITIONS
# ============================================================

def build_models(preprocessor):
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=1,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest Balanced": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Hist Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.1,
                        max_leaf_nodes=31,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


# ============================================================
# 6. THRESHOLD ANALYSIS
# ============================================================

def analyze_thresholds(
    y_true,
    failure_probabilities,
    min_precision=MIN_FAILURE_PRECISION,
):
    rows = []
    y_true = np.asarray(y_true)
    failure_probabilities = np.asarray(failure_probabilities)

    for threshold in THRESHOLD_GRID:
        predictions = (failure_probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        precision = precision_score(y_true, predictions, zero_division=0)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0

        rows.append({
            "threshold": float(threshold),
            "precision_failure": float(precision),
            "recall_failure": float(recall),
            "f1_failure": float(f1),
            "false_positive_rate": float(false_positive_rate),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        })

    results = pd.DataFrame(rows)
    eligible = results[results["precision_failure"] >= min_precision]

    if not eligible.empty:
        # Maximize recall while meeting the minimum precision constraint.
        selected = eligible.sort_values(
            by=["recall_failure", "precision_failure", "FP", "threshold"],
            ascending=[False, False, True, False],
        ).iloc[0]
        constraint_met = True
    else:
        # Fallback if no tested threshold reaches the precision requirement.
        selected = results.sort_values(
            by=["f1_failure", "precision_failure", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
        constraint_met = False

    return results, float(selected["threshold"]), constraint_met


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_failure": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall_failure": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_failure": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "test_observations": int(len(y_true)),
    }


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():
    # 8A. Load and prepare data
    df = load_data()
    X, y, preprocessor = prepare_features(df)

    # 8B. Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    split_dir = RESULTS_DIR / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "train_indices.npy", X_train.index.to_numpy())
    np.save(split_dir / "test_indices.npy", X_test.index.to_numpy())

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print(f"Training failure rate: {y_train.mean():.4f}")
    print(f"Testing failure rate: {y_test.mean():.4f}")

    # 8C. Cross-validation setup
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    models = build_models(preprocessor)
    scoring = {
        "average_precision": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }

    # 8D. Cross-validation model comparison
    print("\n" + "=" * 65)
    print("CROSS-VALIDATION MODEL COMPARISON")
    print("=" * 65)
    cv_rows = []

    for model_name, model in models.items():
        print(f"\nEvaluating: {model_name}")
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )

        row = {"model": model_name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=0))
        cv_rows.append(row)

        print(
            f"Average Precision: {row['average_precision_mean']:.4f} "
            f"+/- {row['average_precision_std']:.4f}"
        )
        print(
            f"F1: {row['f1_mean']:.4f} | "
            f"Recall: {row['recall_mean']:.4f} | "
            f"ROC-AUC: {row['roc_auc_mean']:.4f}"
        )

    cv_results = pd.DataFrame(cv_rows).sort_values(
        by="average_precision_mean", ascending=False
    )
    cv_results.to_csv(RESULTS_DIR / "training_cv_comparison.csv", index=False)
    print("\nCV comparison:")
    print(cv_results.to_string(index=False))

    best_model_name = str(cv_results.iloc[0]["model"])
    best_model = clone(models[best_model_name])
    print(f"\nSelected model by mean CV Average Precision: {best_model_name}")

    # 8E. Out-of-fold probabilities for threshold selection
    print("\n" + "=" * 65)
    print("OUT-OF-FOLD THRESHOLD ANALYSIS")
    print("=" * 65)
    oof_probabilities = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    threshold_results, selected_threshold, constraint_met = analyze_thresholds(
        y_true=y_train,
        failure_probabilities=oof_probabilities,
    )
    threshold_results.to_csv(
        RESULTS_DIR / "threshold_analysis_oof.csv", index=False
    )

    selected_row = threshold_results.loc[
        threshold_results["threshold"] == selected_threshold
    ].iloc[0]
    print(f"\nSelected threshold: {selected_threshold:.2f}")
    print(
        f"Minimum precision requirement ({MIN_FAILURE_PRECISION:.2f}) "
        f"met on OOF: {constraint_met}"
    )
    print(f"OOF failure precision: {selected_row['precision_failure']:.4f}")
    print(f"OOF failure recall: {selected_row['recall_failure']:.4f}")
    print(f"OOF failure F1: {selected_row['f1_failure']:.4f}")

    # 8F. Fit final model and evaluate the held-out test set
    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)
    best_model.fit(X_train, y_train)
    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=selected_threshold,
    )
    test_metrics.update({
        "selected_model": best_model_name,
        "threshold_selection_method": "Training-set out-of-fold predictions",
        "minimum_precision_constraint": MIN_FAILURE_PRECISION,
        "precision_constraint_met_on_oof": bool(constraint_met),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    })

    with open(RESULTS_DIR / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=4)

    print("\nFinal test metrics:")
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # 8G. Save confusion matrix
    test_predictions = (test_probabilities >= selected_threshold).astype(int)
    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Failure", "Failure"],
    )
    display.plot(values_format="d")
    plt.title(
        f"Confusion Matrix - {best_model_name}\n"
        f"Threshold = {selected_threshold:.2f}"
    )
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 8H. Save precision-recall curve
    pr_display = PrecisionRecallDisplay.from_predictions(
        y_test,
        test_probabilities,
        name=best_model_name,
    )
    pr_display.ax_.set_title(f"Precision-Recall Curve - {best_model_name}")
    pr_display.ax_.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "pr_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # 8I. Save trained model and feature columns
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as file:
        json.dump(X.columns.tolist(), file, indent=4)

    # 8J. Save experiment metadata.
    # Classifier parameters are converted to JSON-safe primitive values.
    classifier_params = best_model.named_steps["classifier"].get_params()
    json_safe_params = {
        key: value
        for key, value in classifier_params.items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }

    metadata = {
        "dataset": DATA_PATH.name,
        "dataset_sha256": calculate_sha256(DATA_PATH),
        "target": TARGET,
        "selected_model": best_model_name,
        "selected_threshold": float(selected_threshold),
        "threshold_selection_method": "Training-set out-of-fold predictions",
        "minimum_failure_precision": MIN_FAILURE_PRECISION,
        "precision_constraint_met_on_oof": bool(constraint_met),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": N_SPLITS,
        "cv_type": "StratifiedKFold",
        "cv_shuffle": True,
        "number_of_samples": int(len(df)),
        "number_of_training_samples": int(len(X_train)),
        "number_of_test_samples": int(len(X_test)),
        "number_of_features": int(X.shape[1]),
        "feature_columns": X.columns.tolist(),
        "numeric_features": [col for col in X.columns if col != "Type"],
        "categorical_features": ["Type"] if "Type" in X.columns else [],
        "dataset_failure_rate": float(y.mean()),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "model_hyperparameters": json_safe_params,
        "limitations": [
            "AI4I 2020 is a synthetic predictive-maintenance dataset.",
            "Test results are specific to this dataset and split.",
            "Threshold selection is based on training-set OOF predictions.",
            "The precision constraint is assessed on OOF predictions, "
            "not guaranteed on unseen test data.",
            "Further validation on real industrial data is required.",
        ],
    }

    with open(
        RESULTS_DIR / "experiment_metadata.json", "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    # 8K. Completion summary
    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)
    print(f"Selected model: {best_model_name}")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Model saved: {model_path}")
    print(f"Metrics saved: {RESULTS_DIR / 'test_metrics.json'}")
    print(f"CV results saved: {RESULTS_DIR / 'training_cv_comparison.csv'}")
    print(f"Threshold results saved: {RESULTS_DIR / 'threshold_analysis_oof.csv'}")
    print(f"Metadata saved: {RESULTS_DIR / 'experiment_metadata.json'}")
    print(f"Split indices saved: {split_dir}")
    print(f"Confusion matrix saved: {RESULTS_DIR / 'confusion_matrix.png'}")
    print(f"Precision-recall curve saved: {RESULTS_DIR / 'pr_curve.png'}")


if __name__ == "__main__":
    main()
