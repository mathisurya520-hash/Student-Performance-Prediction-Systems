"""Model loading, input validation, preprocessing, and evaluation utilities."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "student_performance_model.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.pkl"
DATASET_PATH = BASE_DIR / "student-por.csv"

NUMERIC_BOUNDS: dict[str, tuple[int, int]] = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
}

CATEGORICAL_OPTIONS: dict[str, tuple[str, ...]] = {
    "school": ("GP", "MS"),
    "sex": ("F", "M"),
    "address": ("U", "R"),
    "famsize": ("GT3", "LE3"),
    "Pstatus": ("T", "A"),
    "Mjob": ("at_home", "health", "other", "services", "teacher"),
    "Fjob": ("at_home", "health", "other", "services", "teacher"),
    "reason": ("course", "home", "reputation", "other"),
    "guardian": ("mother", "father", "other"),
    "schoolsup": ("yes", "no"),
    "famsup": ("yes", "no"),
    "paid": ("yes", "no"),
    "activities": ("yes", "no"),
    "nursery": ("yes", "no"),
    "higher": ("yes", "no"),
    "internet": ("yes", "no"),
    "romantic": ("yes", "no"),
}

RAW_INPUT_FEATURES: tuple[str, ...] = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
)


def load_model_and_features() -> tuple[Any, list[str]]:
    """Load the pre-trained Decision Tree model and exact feature column order."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model file not found: {MODEL_PATH}")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Feature columns file not found: {FEATURES_PATH}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with MODEL_PATH.open("rb") as f:
            model = pickle.load(f)
    with FEATURES_PATH.open("rb") as f:
        feature_columns = list(pickle.load(f))

    return model, feature_columns


def load_dataset() -> pd.DataFrame:
    """Load the Portuguese Student Performance dataset and derive Pass/Fail target."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    df["Result"] = np.where(df["G3"] >= 10, "Pass", "Fail")
    return df


def validate_and_sanitize_input(raw_input: dict[str, Any]) -> dict[str, Any]:
    """Validate all 32 raw student features and coerce values into valid bounds."""
    if not isinstance(raw_input, dict):
        raise ValueError("Student input must be a dictionary of feature values.")

    missing = [col for col in RAW_INPUT_FEATURES if col not in raw_input or raw_input[col] is None]
    if missing:
        raise ValueError(f"Missing required student input fields: {', '.join(missing)}")

    cleaned: dict[str, Any] = {}
    for col in RAW_INPUT_FEATURES:
        val = raw_input[col]
        if col in NUMERIC_BOUNDS:
            try:
                num_val = int(round(float(val)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{col}': {val}") from exc
            low, high = NUMERIC_BOUNDS[col]
            if num_val < low or num_val > high:
                raise ValueError(f"Value for '{col}' ({num_val}) must be between {low} and {high}.")
            cleaned[col] = num_val
        else:
            str_val = str(val).strip()
            allowed = CATEGORICAL_OPTIONS[col]
            if str_val not in allowed:
                raise ValueError(
                    f"Invalid category for '{col}': '{str_val}'. Expected one of {allowed}."
                )
            cleaned[col] = str_val

    return cleaned


def preprocess_input(raw_input: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    """Apply training-consistent one-hot encoding and align to exact feature order."""
    cleaned = validate_and_sanitize_input(raw_input)
    input_df = pd.DataFrame([cleaned])
    encoded = pd.get_dummies(input_df, drop_first=False)
    aligned = encoded.reindex(columns=feature_columns, fill_value=0)
    return aligned.astype(float)


def predict_student_performance(
    raw_input: dict[str, Any],
    model: Any,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Run inference using the loaded model without modifying prediction logic."""
    cleaned = validate_and_sanitize_input(raw_input)
    encoded = preprocess_input(cleaned, feature_columns)

    prediction = str(model.predict(encoded)[0])
    probabilities_raw = model.predict_proba(encoded)[0]
    classes = [str(cls) for cls in model.classes_]
    probabilities = {cls: float(prob) for cls, prob in zip(classes, probabilities_raw)}

    return {
        "prediction": prediction,
        "probabilities": probabilities,
        "confidence": float(probabilities.get(prediction, max(probabilities_raw))),
        "submitted_data": cleaned,
    }


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics directly from student-por.csv."""
    total_records = int(len(df))
    pass_count = int((df["G3"] >= 10).sum())
    fail_count = int((df["G3"] < 10).sum())
    pass_pct = (pass_count / total_records * 100.0) if total_records else 0.0
    fail_pct = (fail_count / total_records * 100.0) if total_records else 0.0

    return {
        "total_records": total_records,
        "total_columns": int(df.shape[1]),
        "input_features": int(df.shape[1] - 2 if "Result" in df.columns else df.shape[1] - 1),
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_pct": pass_pct,
        "fail_pct": fail_pct,
        "avg_g3": float(df["G3"].mean()),
        "avg_absences": float(df["absences"].mean()),
    }


def compute_model_evaluation(
    df: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Evaluate the existing trained model on the exact 80/20 stratified hold-out split."""
    feature_df = df.drop(columns=["G3", "Result"], errors="ignore")
    X = pd.get_dummies(feature_df, drop_first=False).reindex(
        columns=feature_columns, fill_value=0
    ).astype(float)
    y = np.where(df["G3"] >= 10, "Pass", "Fail")

    X_train, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    y_pred = model.predict(X_test)
    labels = ["Fail", "Pass"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report_dict = classification_report(y_test, y_pred, labels=labels, output_dict=True)

    importances = (
        pd.DataFrame(
            {
                "Feature": feature_columns,
                "Importance": getattr(model, "feature_importances_", np.zeros(len(feature_columns))),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_pass": float(precision_score(y_test, y_pred, pos_label="Pass")),
        "recall_pass": float(recall_score(y_test, y_pred, pos_label="Pass")),
        "f1_pass": float(f1_score(y_test, y_pred, pos_label="Pass")),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted")),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "confusion_matrix": cm,
        "labels": labels,
        "classification_report": report_dict,
        "feature_importances": importances,
        "model_params": model.get_params() if hasattr(model, "get_params") else {},
    }
