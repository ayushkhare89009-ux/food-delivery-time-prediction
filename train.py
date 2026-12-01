"""Train the delivery-time model and save its full training record.

Run from the project root:

    python backend/train.py

The saved ``backend/model.json`` is loaded by the FastAPI app and contains
the loss history, every sampled gradient step, the learned parameters and
the test-set metrics, so the UI never has to invent any numbers.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:  # Allow both ``python backend/train.py`` and ``python -m backend.train``.
    from .model import MultipleLinearRegressionGD, original_scale_parameters
    from .preprocessing import (
        CATEGORICAL_FEATURES,
        DATA_PATH,
        NUMERIC_FEATURES,
        TARGET,
        clean_data,
        split_and_prepare,
    )
except ImportError:  # pragma: no cover - script execution
    from model import MultipleLinearRegressionGD, original_scale_parameters
    from preprocessing import (
        CATEGORICAL_FEATURES,
        DATA_PATH,
        NUMERIC_FEATURES,
        TARGET,
        clean_data,
        split_and_prepare,
    )

MODEL_PATH = Path(__file__).with_name("model.json")

LEARNING_RATE = 0.05
ITERATIONS = 2000
SNAPSHOT_EVERY = 40
TEST_SIZE = 0.2
RANDOM_STATE = 42

FEATURE_LABELS = {
    "Distance_km": "Distance (km)",
    "Preparation_Time_min": "Preparation time (min)",
    "Courier_Experience_yrs": "Courier experience (yrs)",
}


def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("Traffic_Level_"):
        return f"Traffic: {name.split('_', 2)[-1]}"
    if name.startswith("Weather_"):
        return f"Weather: {name.split('_', 1)[-1]}"
    return name.replace("_", " ")


def _rounded(values, digits: int = 6) -> list[float]:
    return [round(float(value), digits) for value in values]


def build_feature_records(prepared: dict, weights, gradients, raw_coefficients) -> list[dict]:
    records = []
    for index, name in enumerate(prepared["feature_names"]):
        if name in NUMERIC_FEATURES:
            kind, source, category = "numeric", name, None
        else:
            source = next(
                column for column in CATEGORICAL_FEATURES if name.startswith(f"{column}_")
            )
            kind = "one_hot"
            category = name[len(source) + 1 :]
        records.append(
            {
                "name": name,
                "label": feature_label(name),
                "kind": kind,
                "source": source,
                "category": category,
                "weight": round(float(weights[index]), 6),
                "gradient_final": round(float(gradients[index]), 6),
                "raw_weight": round(float(raw_coefficients[index]), 6),
            }
        )
    return records


def train_and_save(save_path: Path = MODEL_PATH) -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place Food_Delivery_Times.csv in data/."
        )

    raw_df = pd.read_csv(DATA_PATH)
    cleaned_df, dropped_rows = clean_data(raw_df)
    prepared = split_and_prepare(
        cleaned_df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = MultipleLinearRegressionGD(
        learning_rate=LEARNING_RATE,
        iterations=ITERATIONS,
        snapshot_every=SNAPSHOT_EVERY,
    )
    started = time.perf_counter()
    model.fit(prepared["X_train"], prepared["y_train"])
    training_seconds = time.perf_counter() - started

    test_predictions = model.predict(prepared["X_test"])
    mse = float(mean_squared_error(prepared["y_test"], test_predictions))
    metrics = {
        "mae": round(float(mean_absolute_error(prepared["y_test"], test_predictions)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(prepared["y_test"], test_predictions)), 4),
    }

    raw_intercept, raw_coefficients = original_scale_parameters(
        model.weights_,
        model.bias_,
        prepared["scaler_mean"],
        prepared["scaler_scale"],
        numeric_count=len(NUMERIC_FEATURES),
    )

    final_snapshot = model.snapshots_[-1]
    feature_records = build_feature_records(
        prepared, model.weights_, final_snapshot["gradients"], raw_coefficients
    )
    categorical_info = [
        {
            "name": column,
            "options": prepared["categories"][column],
            "baseline": prepared["baselines"][column],
        }
        for column in CATEGORICAL_FEATURES
    ]

    recent_losses = model.loss_history_[-101:]
    relative_change = abs(recent_losses[-1] - recent_losses[0]) / max(
        recent_losses[0], 1e-12
    )

    payload = {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": {
            "algorithm": "Multiple Linear Regression (Batch Gradient Descent)",
            "learning_rate": LEARNING_RATE,
            "iterations": ITERATIONS,
            "snapshot_every": SNAPSHOT_EVERY,
            "feature_count": int(model.n_features_),
            "parameter_count": int(model.n_features_ + 1),
            "train_samples": int(prepared["train_rows"]),
            "test_samples": int(prepared["test_rows"]),
            "training_seconds": round(training_seconds, 4),
            "final_gradient_norm": round(model.gradient_norm_, 8),
            "loss_change_last_100_iterations": round(float(relative_change), 8),
            "target": TARGET,
        },
        "dataset": {
            "file": DATA_PATH.name,
            "total_rows": int(len(raw_df)),
            "rows_used": int(len(cleaned_df)),
            "rows_dropped": int(dropped_rows),
            "target_mean": round(float(cleaned_df[TARGET].mean()), 3),
            "target_std": round(float(cleaned_df[TARGET].std()), 3),
            "target_min": round(float(cleaned_df[TARGET].min()), 3),
            "target_max": round(float(cleaned_df[TARGET].max()), 3),
        },
        "loss": {
            "initial": round(float(model.loss_history_[0]), 4),
            "final": round(float(model.loss_history_[-1]), 4),
            "history": _rounded(model.loss_history_, 4),
        },
        "parameters": {
            "bias": round(float(model.bias_), 6),
            "raw_intercept": round(float(raw_intercept), 6),
            "initial": {
                "weights": _rounded(model.initial_weights_, 6),
                "bias": round(float(model.initial_bias_), 6),
            },
            "features": feature_records,
            "categorical": categorical_info,
        },
        "snapshots": [
            {
                "iteration": snapshot["iteration"],
                "loss_before": round(snapshot["loss_before"], 4),
                "loss_after": round(snapshot["loss_after"], 4),
                "weights_before": _rounded(snapshot["weights_before"]),
                "bias_before": round(snapshot["bias_before"], 6),
                "gradients": _rounded(snapshot["gradients"]),
                "gradient_bias": round(snapshot["gradient_bias"], 6),
                "weights_after": _rounded(snapshot["weights_after"]),
                "bias_after": round(snapshot["bias_after"], 6),
            }
            for snapshot in model.snapshots_
        ],
        "metrics": metrics,
        "test_predictions": {
            "actual": _rounded(prepared["y_test"], 3),
            "predicted": _rounded(test_predictions, 3),
        },
    }

    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = train_and_save()
    metrics = payload["metrics"]
    print(f"Trained on {payload['model']['train_samples']} rows, "
          f"tested on {payload['model']['test_samples']} rows")
    print(f"Initial loss: {payload['loss']['initial']:.4f}  ->  "
          f"final loss: {payload['loss']['final']:.4f}")
    print(f"MAE {metrics['mae']} | MSE {metrics['mse']} | "
          f"RMSE {metrics['rmse']} | R2 {metrics['r2']}")
    print(f"Saved training record to {MODEL_PATH}")


if __name__ == "__main__":
    main()
