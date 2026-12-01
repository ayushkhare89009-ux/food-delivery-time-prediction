"""Data loading and preprocessing for the delivery-time model.

Only sklearn utilities are used here (splitting, encoding, scaling).
The regression itself is trained with NumPy in ``model.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "Food_Delivery_Times.csv"

TARGET = "Delivery_Time_min"
NUMERIC_FEATURES = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
CATEGORICAL_FEATURES = ["Traffic_Level", "Weather"]


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows missing any feature or the target, and normalize text labels."""
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    before = len(df)
    df = df.dropna(subset=required).copy()
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    df[TARGET] = df[TARGET].astype(float)
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype(str).str.strip()
    return df.reset_index(drop=True), before - len(df)


def split_and_prepare(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> dict:
    """Split the data and fit the one-hot encoder + scaler on the training split."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    encoder = OneHotEncoder(
        drop="first", sparse_output=False, handle_unknown="ignore"
    )
    scaler = StandardScaler()
    encoder.fit(train_df[CATEGORICAL_FEATURES])
    scaler.fit(train_df[NUMERIC_FEATURES])

    def transform(frame: pd.DataFrame) -> np.ndarray:
        numeric = scaler.transform(frame[NUMERIC_FEATURES])
        categorical = encoder.transform(frame[CATEGORICAL_FEATURES])
        return np.hstack([numeric, categorical]).astype(float)

    feature_names = NUMERIC_FEATURES + list(
        encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    )

    categories = {
        column: [str(value) for value in values]
        for column, values in zip(encoder.feature_names_in_, encoder.categories_)
    }
    baselines = {
        column: str(values[0]) for column, values in categories.items()
    }

    return {
        "X_train": transform(train_df),
        "X_test": transform(test_df),
        "y_train": train_df[TARGET].to_numpy(dtype=float),
        "y_test": test_df[TARGET].to_numpy(dtype=float),
        "feature_names": [str(name) for name in feature_names],
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "categories": categories,
        "baselines": baselines,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }


def transform_input(features: dict, metadata: dict) -> np.ndarray:
    """Build a raw feature row (numeric values + one-hot columns) in training order.

    Numeric values stay in their original units because inference uses the raw-unit
    coefficients derived from the standardized model at training time.
    """
    values = [float(features[name]) for name in NUMERIC_FEATURES]
    for column in CATEGORICAL_FEATURES:
        options = metadata["categories"][column]
        chosen = str(features[column])
        if chosen not in options:
            raise ValueError(f"Unknown {column} value: {chosen}")
        baseline = metadata["baselines"][column]
        values.extend(1.0 if option == chosen and chosen != baseline else 0.0 for option in options[1:])
    return np.asarray([values], dtype=float)
