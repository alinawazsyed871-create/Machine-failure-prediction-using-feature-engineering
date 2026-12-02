
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "ai4i2020.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
MIN_FAILURE_PRECISION = 0.80

TARGET = "Machine failure"

# Failure-mode indicators and identifiers are excluded.
DROP_COLUMNS = [
    "Machine failure",
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

ENGINEERED_FEATURES = [
    "Temperature difference [K]",
    "Mechanical power [W]",
    "Wear torque interaction",
]


# --------------------------------------------------
# 2. Load data and create engineered features
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

required = [
    TARGET,
    "Air temperature [K]",
    "Process temperature [K]",
    "Torque [Nm]",
    "Rotational speed [rpm]",
    "Tool wear [min]",
]

missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

df["Temperature difference [K]"] = (
    df["Process temperature [K]"]
    - df["Air temperature [K]"]
)

df["Mechanical power [W]"] = (
    df["Torque [Nm]"]
    * df["Rotational speed [rpm]"]
    * (2 * np.pi / 60)
)

df["Wear torque interaction"] = (
    df["Tool wear [min]"] * df["Torque [Nm]"]
)

y = df[TARGET].astype(int)

# Keep only predictors that are not identifiers,
# targets, or failure-mode indicators.
base_columns = [
    col for col in df.columns
    if col not in DROP_COLUMNS + ENGINEERED_FEATURES
]

# Five controlled feature-set comparisons.
feature_sets = {
    "A_Baseline_original": base_columns,

    "B_All_engineered": (
        base_columns + ENGINEERED_FEATURES
    ),

    "C_Without_wear_torque": (
        base_columns
        + [
            "Temperature difference [K]",
            "Mechanical power [W]",
        ]
    ),

    "D_Without_mechanical_power": (
        base_columns
        + [
            "Temperature difference [K]",
            "Wear torque interaction",
        ]
    ),

    "E_Without_temperature_difference": (
        base_columns
        + [
            "Mechanical power [W]",
            "Wear torque interaction",
        ]
    ),
}

# Same held-out observations for every experiment.
X_train, X_test, y_train, y_test = train_test_split(
    df[base_columns + ENGINEERED_FEATURES],
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

threshold_grid = np.round(
    np.arange(0.05, 0.96, 0.05), 2
)


# --------------------------------------------------
# 3. Model and preprocessing
# --------------------------------------------------

def make_pipeline(X):
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline,
         categorical_columns),
    ])

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# --------------------------------------------------
# 4. Choose threshold using training OOF predictions
# --------------------------------------------------

def select_threshold(y_true, probabilities):
    best = None

    for threshold in threshold_grid:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        if precision >= MIN_FAILURE_PRECISION:
            candidate = {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }

            # Maximize recall under the precision constraint.
            if (
                best is None
                or candidate["recall"] > best["recall"]
                or (
                    candidate["recall"] == best["recall"]
                    and candidate["f1"] > best["f1"]
                )
            ):
                best = candidate

    if best is not None:
        return best

    # Fallback if no threshold meets the precision target.
    best = None
    for threshold in threshold_grid:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        candidate = {
            "threshold": float(threshold),
            "precision": float(precision_score(
                y_true, predictions, zero_division=0
            )),
            "recall": float(recall_score(
                y_true, predictions, zero_division=0
            )),
            "f1": float(f1_score(
                y_true, predictions, zero_division=0
            )),
        }

        if best is None or candidate["f1"] > best["f1"]:
            best = candidate

    return best


# --------------------------------------------------
# 5. Run ablation experiments
# --------------------------------------------------

results = []

for experiment_name, columns in feature_sets.items():
    print(f"\nRunning: {experiment_name}")

    Xtr = X_train[columns].copy()
    Xte = X_test[columns].copy()

    pipeline = make_pipeline(Xtr)

    cv_results = cross_validate(
        pipeline,
        Xtr,
        y_train,
        cv=cv,
        scoring={
            "average_precision": "average_precision",
            "roc_auc": "roc_auc",
        },
        n_jobs=-1,
    )

    # Out-of-fold probabilities use training data only.
    oof_probabilities = cross_val_predict(
        clone(pipeline),
        Xtr,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    selected = select_threshold(
        y_train, oof_probabilities
    )

    # Fit once on the complete training split.
    pipeline.fit(Xtr, y_train)
    test_probabilities = pipeline.predict_proba(Xte)[:, 1]

    test_predictions = (
        test_probabilities >= selected["threshold"]
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()

    row = {
        "experiment": experiment_name,
        "feature_count": len(columns),
        "cv_ap_mean": cv_results[
            "test_average_precision"
        ].mean(),
        "cv_ap_std": cv_results[
            "test_average_precision"
        ].std(ddof=1),
        "cv_roc_auc_mean": cv_results[
            "test_roc_auc"
        ].mean(),
        "threshold": selected["threshold"],
        "test_accuracy": accuracy_score(
            y_test, test_predictions
        ),
        "test_precision": precision_score(
            y_test, test_predictions, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, test_predictions, zero_division=0
        ),
        "test_f1": f1_score(
            y_test, test_predictions, zero_division=0
        ),
        "test_roc_auc": roc_auc_score(
            y_test, test_probabilities
        ),
        "test_average_precision": average_precision_score(
            y_test, test_probabilities
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "oof_threshold_precision": selected["precision"],
        "oof_threshold_recall": selected["recall"],
    }

    results.append(row)

    print(
        f"CV AP: {row['cv_ap_mean']:.4f} "
        f"+/- {row['cv_ap_std']:.4f}"
    )
    print(f"Threshold: {row['threshold']:.2f}")
    print(f"Test precision: {row['test_precision']:.4f}")
    print(f"Test recall: {row['test_recall']:.4f}")
    print(f"Test F1: {row['test_f1']:.4f}")
    print(f"Test AP: {row['test_average_precision']:.4f}")


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "feature_ablation_results.csv",
    index=False,
)

print("\n" + "=" * 65)
print("FEATURE ABLATION RESULTS")
print("=" * 65)

print(
    results_df[
        [
            "experiment",
            "cv_ap_mean",
            "cv_ap_std",
            "threshold",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_average_precision",
        ]
    ].to_string(index=False, float_format="%.4f")
)

print(
    "\nSaved to:",
    RESULTS_DIR / "feature_ablation_results.csv"
)
