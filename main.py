"""FastAPI backend for the food delivery time predictor.

Endpoints:
    POST /predict         - predict delivery time for one order
    GET  /training-info   - loss history, sampled gradient steps, parameters
    GET  /metrics         - held-out test metrics and actual/predicted pairs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:  # Allow both ``uvicorn backend.main:app`` and ``python backend/main.py``.
    from .preprocessing import transform_input
    from .train import MODEL_PATH, train_and_save
except ImportError:  # pragma: no cover - script execution
    from preprocessing import transform_input
    from train import MODEL_PATH, train_and_save

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Food Delivery Time Predictor",
    description="Multiple linear regression trained with hand-written batch gradient descent.",
    version="1.0.0",
)

# Allows opening frontend/index.html directly while the API runs on port 8000.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_payload: dict | None = None


def get_payload() -> dict:
    """Load the saved training record, training once if it does not exist yet."""
    global _payload
    if _payload is None:
        if MODEL_PATH.exists():
            _payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        else:
            _payload = train_and_save()
    return _payload


class PredictionRequest(BaseModel):
    distance_km: float = Field(..., gt=0, le=100, description="Delivery distance in km")
    preparation_time_min: float = Field(
        ..., ge=0, le=180, description="Food preparation time in minutes"
    )
    traffic_level: Literal["Low", "Medium", "High"]
    weather: Literal["Clear", "Foggy", "Rainy", "Snowy", "Windy"]
    courier_experience_yrs: float = Field(
        ..., ge=0, le=50, description="Courier experience in years"
    )


class PredictionResponse(BaseModel):
    predicted_delivery_time_min: float


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    payload = get_payload()
    parameters = payload["parameters"]

    metadata = {
        "categories": {item["name"]: item["options"] for item in parameters["categorical"]},
        "baselines": {item["name"]: item["baseline"] for item in parameters["categorical"]},
    }
    features = {
        "Distance_km": request.distance_km,
        "Preparation_Time_min": request.preparation_time_min,
        "Traffic_Level": request.traffic_level,
        "Weather": request.weather,
        "Courier_Experience_yrs": request.courier_experience_yrs,
    }
    try:
        feature_row = transform_input(features, metadata)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    weights = np.array([feature["raw_weight"] for feature in parameters["features"]])
    # Training used standardized numeric features; raw-unit coefficients were
    # derived from those weights, so the API can score original inputs directly.
    prediction = float(np.dot(feature_row.ravel(), weights) + parameters["raw_intercept"])
    return PredictionResponse(predicted_delivery_time_min=round(prediction, 2))


@app.get("/training-info")
def training_info() -> dict:
    payload = get_payload()
    return {
        "trained_at": payload["trained_at"],
        "model": payload["model"],
        "dataset": payload["dataset"],
        "loss": payload["loss"],
        "parameters": payload["parameters"],
        "snapshots": payload["snapshots"],
    }


@app.get("/metrics")
def metrics() -> dict:
    payload = get_payload()
    return {
        "metrics": payload["metrics"],
        "test_samples": payload["model"]["test_samples"],
        "train_samples": payload["model"]["train_samples"],
        "test_predictions": payload["test_predictions"],
    }


# Serve the frontend from the same origin, so no separate web server is needed.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
