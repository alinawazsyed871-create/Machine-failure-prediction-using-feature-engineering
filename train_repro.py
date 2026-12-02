
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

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

# Select a threshold that maximizes failure recall while keeping
# failure precision at or above this value, where possible.
MIN_FAILURE_PRECISION = 0.80
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

for directory in (DATA_DIR, RESULTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at:\n{DATA_PATH}\n\n"
            "Download the AI4I 2020 Predictive Maintenance dataset "
            "and save the CSV as data/ai4i2020.csv."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    print("\nDataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index())

    return df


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

    # Temperature difference
    df["Temperature difference [K]"] = (
        df["Process temperature [K]"] - df["Air temperature [K]"]
    )

    # Mechanical power = torque * angular velocity
    df["Mechanical power [W]"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
        * (2 * np.pi / 60)
    )

    # Interaction feature
    df["Wear torque interaction"] = (
        df["Tool wear [min]"] * df["Torque [Nm]"]
    )

    return df


# ============================================================
# 4. PREPARE FEATURES WITHOUT TARGET LEAKAGE
# ============================================================

def prepare_features(df):
    df = engineer_features(df)

    y = df[TARGET].astype(int)

    # Exclude identifiers and failure-mode labels.
    # TWF, HDF, PWF, OSF and RNF directly describe failure types
    # and should not be used to predict the target.
    columns_to_drop = [
        TARGET,
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    X = df.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    # Convert numeric-looking feature columns to numeric types.
    for col in X.columns:
        if col != "Type":
            X[col] = pd.to_numeric(X[col], errors="coerce")
    categorical_features = X.select_dtypes(include=["object", "category", "str"]
    ).columns.tolist()

    numeric_features = [
        col for col in X.columns
        if col not in categorical_features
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
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    print(f"\nNumber of input features: {X.shape[1]}")
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")

    return X, y, preprocessor


# ============================================================
# 5. DEFINE MODELS
# ============================================================

def build_models(preprocessor):
    models = {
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

    return models


# ============================================================
# 6. THRESHOLD ANALYSIS USING OOF PREDICTIONS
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
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        false_positive_rate = (
            fp / (fp + tn) if (fp + tn) else 0.0
        )

        rows.append(
            {
                "threshold": float(threshold),
                "precision_failure": precision,
                "recall_failure": recall,
                "f1_failure": f1,
                "false_positive_rate": false_positive_rate,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

    results = pd.DataFrame(rows)

    eligible = results[
        results["precision_failure"] >= min_precision
    ]

    if not eligible.empty:
        # Primary goal: maximize recall while respecting the
        # minimum precision requirement.
        selected = eligible.sort_values(
            by=[
                "recall_failure",
                "precision_failure",
                "FP",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        constraint_met = True

    else:
        # If no threshold meets the precision constraint,
        # choose the threshold with the highest F1 score.
        selected = results.sort_values(
            by=["f1_failure", "precision_failure"],
            ascending=[False, False],
        ).iloc[0]

        constraint_met = False

    selected_threshold = float(selected["threshold"])

    return results, selected_threshold, constraint_met


# ============================================================
# 7. METRIC HELPER
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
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
    }


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():
    # Load and prepare data
    df = load_data()
    X, y, preprocessor = prepare_features(df)

    # Split the dataset before fitting preprocessing or models.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Training failure rate:", round(y_train.mean(), 4))
    print("Testing failure rate:", round(y_test.mean(), 4))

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

    # --------------------------------------------------------
    # 8A. CROSS-VALIDATION MODEL COMPARISON
    # --------------------------------------------------------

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
        )

        row = {"model": model_name}

        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))

        cv_rows.append(row)

        print(
            f"Average Precision: "
            f"{row['average_precision_mean']:.4f} "
            f"+/- {row['average_precision_std']:.4f}"
        )
        print(
            f"F1: {row['f1_mean']:.4f} | "
            f"Recall: {row['recall_mean']:.4f} | "
            f"ROC-AUC: {row['roc_auc_mean']:.4f}"
        )

    cv_results = pd.DataFrame(cv_rows).sort_values(
        by="average_precision_mean",
        ascending=False,
    )

    cv_results.to_csv(
        RESULTS_DIR / "training_cv_comparison.csv",
        index=False,
    )

    print("\nCV comparison saved to results/training_cv_comparison.csv")
    print(cv_results.to_string(index=False))

    best_model_name = str(cv_results.iloc[0]["model"])
    best_model = clone(models[best_model_name])

    print(f"\nSelected model by CV Average Precision: {best_model_name}")

    # --------------------------------------------------------
    # 8B. OOF PREDICTIONS FOR THRESHOLD SELECTION
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("OUT-OF-FOLD THRESHOLD ANALYSIS")
    print("=" * 65)

    # Each training sample receives a probability from a model
    # that did not train on that sample.
    # The held-out test set is not used here.
    oof_probabilities = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    threshold_results, selected_threshold, constraint_met = (
        analyze_thresholds(
            y_true=y_train,
            failure_probabilities=oof_probabilities,
        )
    )

    threshold_results.to_csv(
        RESULTS_DIR / "threshold_analysis_oof.csv",
        index=False,
    )

    print(
        "\nOOF threshold analysis saved to "
        "results/threshold_analysis_oof.csv"
    )

    print(
        f"\nSelected threshold: {selected_threshold:.2f}"
    )
    print(
        f"Minimum precision constraint ({MIN_FAILURE_PRECISION:.2f}) "
        f"met: {constraint_met}"
    )

    selected_row = threshold_results.loc[
        threshold_results["threshold"] == selected_threshold
    ].iloc[0]

    print(
        f"OOF failure precision: "
        f"{selected_row['precision_failure']:.4f}"
    )
    print(
        f"OOF failure recall: "
        f"{selected_row['recall_failure']:.4f}"
    )
    print(
        f"OOF failure F1: "
        f"{selected_row['f1_failure']:.4f}"
    )

    # --------------------------------------------------------
    # 8C. FIT FINAL MODEL AND EVALUATE TEST SET ONCE
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    best_model.fit(X_train, y_train)

    # Evaluate the held-out test set only after selecting the
    # threshold using training-set OOF predictions.
    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_true=y_test,
        probabilities=test_probabilities,
        threshold=selected_threshold,
    )

    test_metrics["selected_model"] = best_model_name
    test_metrics["threshold_selection_method"] = (
        "Training-set out-of-fold predictions"
    )
    test_metrics["minimum_precision_constraint"] = (
        MIN_FAILURE_PRECISION
    )
    test_metrics["precision_constraint_met_on_oof"] = (
        bool(constraint_met)
    )
    test_metrics["test_size"] = TEST_SIZE
    test_metrics["random_state"] = RANDOM_STATE

    with open(RESULTS_DIR / "test_metrics.json", "w") as file:
        json.dump(test_metrics, file, indent=4)

    print("\nFinal test metrics:")
    for key, value in test_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # --------------------------------------------------------
    # 8D. SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    test_predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1],
    )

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

    # --------------------------------------------------------
    # 8E. SAVE PRECISION-RECALL CURVE
    # --------------------------------------------------------

    pr_display = PrecisionRecallDisplay.from_predictions(
        y_test,
        test_probabilities,
        name=best_model_name,
    )

    pr_display.ax_.set_title(
        f"Precision-Recall Curve - {best_model_name}"
    )
    pr_display.ax_.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "pr_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # --------------------------------------------------------
    # 8F. SAVE MODEL AND METADATA
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        MODELS_DIR / "best_model.joblib",
    )

    with open(MODELS_DIR / "feature_columns.json", "w") as file:
        json.dump(X.columns.tolist(), file, indent=4)

    metadata = {
        "dataset": DATA_PATH.name,
        "target": TARGET,
        "selected_model": best_model_name,
        "selected_threshold": selected_threshold,
        "threshold_selection_method": (
            "Training-set out-of-fold predictions"
        ),
        "minimum_failure_precision": MIN_FAILURE_PRECISION,
        "precision_constraint_met_on_oof": bool(constraint_met),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": N_SPLITS,
        "number_of_samples": int(len(df)),
        "number_of_features": int(X.shape[1]),
        "feature_columns": X.columns.tolist(),
        "dataset_failure_rate": float(y.mean()),
        "limitations": [
            "AI4I 2020 is a synthetic predictive-maintenance dataset.",
            "Test results are specific to this dataset and split.",
            "Threshold selection is based on training-set OOF predictions.",
            "Further validation on real industrial data is required.",
        ],
    }

    with open(
        RESULTS_DIR / "experiment_metadata.json",
        "w",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)
    print(f"Best model: {best_model_name}")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Model saved: {MODELS_DIR / 'best_model.joblib'}")
    print(f"Metrics saved: {RESULTS_DIR / 'test_metrics.json'}")
    print(f"CV results: {RESULTS_DIR / 'training_cv_comparison.csv'}")
    print(f"Threshold results: {RESULTS_DIR / 'threshold_analysis_oof.csv'}")
    print(f"Confusion matrix: {RESULTS_DIR / 'confusion_matrix.png'}")
    print(f"Precision-recall curve: {RESULTS_DIR / 'pr_curve.png'}")


if __name__ == "__main__":
    main()
