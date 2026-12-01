# Food Delivery Time Predictor

A small end-to-end machine learning project that predicts food delivery time with
**multiple linear regression trained by hand-written batch gradient descent**.
The FastAPI backend exposes the model and its real training history; the frontend
visualizes predictions, every sampled gradient step, and the test-set metrics.

## Features

- Predict delivery time from distance, preparation time, traffic, weather and courier experience.
- Batch gradient descent implemented from scratch with NumPy (no sklearn estimator).
- Loss-vs-iteration chart from the real 2,000-iteration training run.
- Step-by-step update inspector: weights, gradients, learning rate, `α × gradient`, updated weights.
- Parameter-evolution chart and actual-vs-predicted scatter plot.
- MAE, MSE, RMSE and R² on a held-out test set.
- Single FastAPI process serves both the API and the static frontend.

## Project structure

```
backend/
  preprocessing.py   # cleaning, split, one-hot encoding, standardization
  model.py           # MultipleLinearRegressionGD (forward pass, MSE, gradients, updates)
  train.py           # trains, evaluates, writes backend/model.json
  main.py            # FastAPI endpoints + static frontend
  model.json         # saved training record (generated, already included)
frontend/
  index.html
  style.css
  script.js
  chart.umd.min.js   # Chart.js 4.4.7, vendored so the UI works offline
data/
  Food_Delivery_Times.csv
requirements.txt
```

## Run it

From the project root:

```bash
pip install -r requirements.txt
python backend/train.py
uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000>. The API docs are at <http://127.0.0.1:8000/docs>.

`backend/model.json` is included, so the app also starts without retraining:
if the file is missing, the backend trains once automatically on first use.
Re-run `python backend/train.py` after changing the dataset or hyperparameters.

## Model

The target is `Delivery_Time_min`. The inputs are:

| Feature | Handling |
| --- | --- |
| `Distance_km` | numeric, standardized |
| `Preparation_Time_min` | numeric, standardized |
| `Courier_Experience_yrs` | numeric, standardized |
| `Traffic_Level` | one-hot, baseline `High` |
| `Weather` | one-hot, baseline `Clear` |

That produces **9 weights plus a bias**. Rows missing a required field are dropped
(89 of 1,000), then the data is split 80/20 with `random_state=42`.

For each iteration, with `ŷ = Xw + b`:

```
L       = (1/n) Σ (ŷᵢ − yᵢ)²
∂L/∂wⱼ  = (2/n) Σ (ŷᵢ − yᵢ) xᵢⱼ
∂L/∂b   = (2/n) Σ (ŷᵢ − yᵢ)
wⱼ     ← wⱼ − α · ∂L/∂wⱼ
b       ← b − α · ∂L/∂b
```

Hyperparameters: `α = 0.05`, 2,000 full-batch iterations, weights and bias
initialized to zero. A checkpoint (weights, gradients, losses) is saved every
40 iterations; these are the only numbers the UI displays. sklearn is used only
for the train/test split, encoding/scaling and metric functions.

## API

- `POST /predict` — body:
  ```json
  {
    "distance_km": 7.93,
    "preparation_time_min": 12,
    "traffic_level": "Low",
    "weather": "Windy",
    "courier_experience_yrs": 1.0
  }
  ```
  Returns `{"predicted_delivery_time_min": 42.25}`.
- `GET /training-info` — hyperparameters, dataset summary, full loss history,
  learned parameters, and sampled gradient steps.
- `GET /metrics` — MAE/MSE/RMSE/R² plus actual and predicted test values.
