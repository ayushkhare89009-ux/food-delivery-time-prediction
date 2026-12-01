const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

const state = {
  info: null,
  metrics: null,
  snapshots: [],
  snapshotIndex: 0,
  charts: {},
};

const $ = (id) => document.getElementById(id);

const fmt = (value, digits = 2) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  let number = Number(value);
  if (Math.abs(number) < 0.5 * 10 ** -digits) number = 0;
  return number.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
};

const fmtInt = (value) => Number(value).toLocaleString("en-US");

const fmtCell = (value, digits = 4) => {
  const abs = Math.abs(value);
  if (abs !== 0 && abs < 0.001) return Number(value).toExponential(2);
  return fmt(value, digits);
};

const gradientClass = (value) => {
  if (value > 0) return "num-negative";
  if (value < 0) return "num-positive";
  return "";
};

document.addEventListener("DOMContentLoaded", init);

async function init() {
  bindPredictionForm();
  bindSlider();

  try {
    const [infoResponse, metricsResponse] = await Promise.all([
      fetch(`${API_BASE}/training-info`),
      fetch(`${API_BASE}/metrics`),
    ]);

    if (!infoResponse.ok) throw new Error(`training-info returned ${infoResponse.status}`);
    if (!metricsResponse.ok) throw new Error(`metrics returned ${metricsResponse.status}`);

    state.info = await infoResponse.json();
    state.metrics = await metricsResponse.json();

    renderTraining(state.info);
    renderMetrics(state.metrics);
    buildCharts();
  } catch (error) {
    showLoadError(error);
  }
}

/* ----------------------------- Prediction ----------------------------- */

function bindPredictionForm() {
  const form = $("predict-form");

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }

    const button = $("predict-btn");
    const errorEl = $("predict-error");
    errorEl.hidden = true;
    button.disabled = true;
    button.textContent = "Predicting…";

    const payload = {
      distance_km: Number($("distance").value),
      preparation_time_min: Number($("prep").value),
      traffic_level: $("traffic").value,
      weather: $("weather").value,
      courier_experience_yrs: Number($("experience").value),
    };

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => null);
        const detail = Array.isArray(data?.detail)
          ? data.detail.map((item) => item.msg).join(", ")
          : data?.detail;
        throw new Error(detail || `prediction failed (${response.status})`);
      }

      const data = await response.json();
      const minutes = Number(data.predicted_delivery_time_min);

      $("prediction-value").textContent = fmt(minutes, 1);
      $("prediction-note").textContent =
        `${payload.distance_km} km · ${payload.preparation_time_min} min prep · ` +
        `${payload.traffic_level} traffic · ${payload.weather} · ` +
        `${payload.courier_experience_yrs} yr courier experience`;
    } catch (error) {
      $("prediction-note").textContent = "Prediction could not be calculated.";
      errorEl.textContent = `Request error: ${error.message}`;
      errorEl.hidden = false;
    } finally {
      button.disabled = false;
      button.textContent = "Predict delivery time";
    }
  });
}

/* ------------------------------ Training ------------------------------ */

function renderTraining(info) {
  const { model, dataset, loss, parameters, snapshots } = info;
  state.snapshots = snapshots;

  $("hero-iterations").textContent = `${fmtInt(model.iterations)} iterations`;
  $("hero-features").textContent = `${model.feature_count} weights · ${model.parameter_count} parameters`;

  $("stat-iterations").textContent = fmtInt(model.iterations);
  $("stat-lr").textContent = String(model.learning_rate);
  $("stat-rows").textContent = `${fmtInt(model.train_samples)} / ${fmtInt(model.test_samples)}`;
  $("stat-params").textContent = `${model.feature_count} weights + 1 bias`;
  $("stat-initial").textContent = fmt(loss.initial, 2);
  $("stat-final").textContent = fmt(loss.final, 2);
  $("stat-time").textContent = `${fmt(model.training_seconds, 3)} s`;

  $("initial-loss").textContent = fmt(loss.initial, 2);
  $("final-loss").textContent = fmt(loss.final, 2);
  $("loss-reduction").textContent = `${fmt((1 - loss.final / loss.initial) * 100, 2)}%`;

  $("baseline-note").textContent = parameters.categorical
    .map((item) => `${item.name.replace(/_/g, " ").toLowerCase()} = ${item.baseline}`)
    .join(", ");

  $("dataset-stats").querySelectorAll("dd")[0].textContent = fmtInt(dataset.rows_used);
  $("dataset-stats").querySelectorAll("dd")[1].textContent = fmtInt(dataset.rows_dropped);
  $("dataset-stats").querySelectorAll("dd")[2].textContent = `${fmt(dataset.target_mean, 1)} min`;
  $("dataset-stats").querySelectorAll("dd")[3].textContent =
    `${fmt(dataset.target_min, 0)} – ${fmt(dataset.target_max, 0)} min`;

  const trainedAt = new Date(info.trained_at);
  $("footer-meta").textContent = Number.isNaN(trainedAt.getTime())
    ? "FastAPI + Chart.js"
    : `Trained ${trainedAt.toLocaleString()} · FastAPI + Chart.js`;

  populateCategoricalSelects(parameters.categorical);

  const slider = $("step-slider");
  slider.max = String(Math.max(snapshots.length - 1, 0));
  slider.value = "0";
  renderSnapshot(0);
}

function populateCategoricalSelects(categorical) {
  for (const item of categorical) {
    const select = item.name === "Traffic_Level" ? $("traffic") : $("weather");
    if (!select) continue;
    const preferred = select.value;
    select.replaceChildren(...item.options.map((option) => new Option(option, option)));
    select.value = item.options.includes(preferred) ? preferred : item.options[0];
  }
}

function bindSlider() {
  $("step-slider").addEventListener("input", (event) => {
    renderSnapshot(Number(event.target.value));
  });
  $("prev-step").addEventListener("click", () => {
    renderSnapshot(Math.max(0, state.snapshotIndex - 1));
  });
  $("next-step").addEventListener("click", () => {
    renderSnapshot(Math.min(state.snapshots.length - 1, state.snapshotIndex + 1));
  });
}

function renderSnapshot(index) {
  const snapshot = state.snapshots[index];
  if (!snapshot || !state.info) return;

  state.snapshotIndex = index;
  const { model, parameters } = state.info;
  const learningRate = model.learning_rate;

  $("snapshot-iteration").textContent =
    `Iteration ${fmtInt(snapshot.iteration)} of ${fmtInt(model.iterations)}`;
  $("loss-before").textContent = fmt(snapshot.loss_before, 4);
  $("loss-after").textContent = fmt(snapshot.loss_after, 4);
  $("step-lr").textContent = String(learningRate);

  const rows = parameters.features.map((feature, featureIndex) =>
    parameterRow(
      feature.label,
      snapshot.weights_before[featureIndex],
      snapshot.gradients[featureIndex],
      snapshot.weights_after[featureIndex],
      learningRate
    )
  );

  rows.push(
    parameterRow(
      "Bias (b)",
      snapshot.bias_before,
      snapshot.gradient_bias,
      snapshot.bias_after,
      learningRate,
      true
    )
  );

  $("calc-body").innerHTML = rows.join("");
  $("step-slider").value = String(index);
  $("prev-step").disabled = index === 0;
  $("next-step").disabled = index === state.snapshots.length - 1;
}

function parameterRow(label, weight, gradient, updatedWeight, learningRate, isBias = false) {
  const scaledGradient = learningRate * gradient;
  return `
    <tr${isBias ? ' class="bias-row"' : ""}>
      <td>${label}</td>
      <td>${fmtCell(weight)}</td>
      <td class="${gradientClass(gradient)}">${fmtCell(gradient)}</td>
      <td class="${gradientClass(scaledGradient)}">${fmtCell(scaledGradient)}</td>
      <td>${fmtCell(updatedWeight)}</td>
    </tr>`;
}

/* ------------------------------- Metrics ------------------------------ */

function renderMetrics(data) {
  const metrics = data.metrics;

  $("metric-mae").textContent = fmt(metrics.mae, 2);
  $("metric-mse").textContent = fmt(metrics.mse, 2);
  $("metric-rmse").textContent = fmt(metrics.rmse, 2);
  $("metric-r2").textContent = fmt(metrics.r2, 3);

  $("result-rmse").textContent = `${fmt(metrics.rmse, 2)} min`;
  $("hero-r2").textContent = `R² ${fmt(metrics.r2, 3)}`;
  $("test-count").textContent =
    `Evaluated on ${fmtInt(data.test_samples)} held-out orders the model never saw during training.`;
}

/* -------------------------------- Charts ------------------------------ */

function buildCharts() {
  if (typeof Chart === "undefined") {
    showLoadError(new Error("Chart.js failed to load. Check frontend/chart.umd.min.js."));
    return;
  }

  Chart.defaults.font.family = '"Segoe UI", system-ui, -apple-system, sans-serif';
  Chart.defaults.font.size = 11;
  Chart.defaults.color = "#64748b";

  buildLossChart(state.info.loss.history);
  buildParameterChart(state.info);
  buildScatterChart(state.metrics);
}

function chartScales(xTitle, yTitle) {
  return {
    x: {
      title: { display: true, text: xTitle, color: "#64748b", font: { size: 11, weight: "600" } },
      grid: { color: "#eef1f7" },
      border: { display: false },
      ticks: { maxTicksLimit: 8 },
    },
    y: {
      title: { display: true, text: yTitle, color: "#64748b", font: { size: 11, weight: "600" } },
      grid: { color: "#eef1f7" },
      border: { display: false },
    },
  };
}

function buildLossChart(history) {
  const canvas = $("loss-chart");
  const context = canvas.getContext("2d");
  const gradient = context.createLinearGradient(0, 0, 0, 330);
  gradient.addColorStop(0, "rgba(79, 70, 229, 0.20)");
  gradient.addColorStop(1, "rgba(79, 70, 229, 0.01)");

  state.charts.loss = new Chart(canvas, {
    type: "line",
    data: {
      labels: history.map((_, index) => index),
      datasets: [
        {
          label: "Mean squared error",
          data: history,
          borderColor: "#4f46e5",
          backgroundColor: gradient,
          borderWidth: 2,
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 3,
          tension: 0.15,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => `Iteration ${fmtInt(items[0].label)}`,
            label: (item) => ` MSE: ${fmt(item.parsed.y, 4)}`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "Iteration", color: "#64748b", font: { size: 11, weight: "600" } },
          grid: { color: "#eef1f7" },
          border: { display: false },
          ticks: { maxTicksLimit: 8 },
        },
        y: {
          type: $("log-scale").checked ? "logarithmic" : "linear",
          title: { display: true, text: "Mean squared error", color: "#64748b", font: { size: 11, weight: "600" } },
          grid: { color: "#eef1f7" },
          border: { display: false },
          ticks: {
            maxTicksLimit: 6,
            callback: (value) =>
              value >= 1000 ? `${(value / 1000).toFixed(1)}k` : fmtInt(value),
          },
        },
      },
    },
  });

  $("log-scale").addEventListener("change", (event) => {
    if (!state.charts.loss) return;
    state.charts.loss.options.scales.y.type = event.target.checked ? "logarithmic" : "linear";
    state.charts.loss.update();
  });
}

const PARAM_COLORS = [
  "#4f46e5",
  "#0ea5e9",
  "#14b8a6",
  "#f59e0b",
  "#ef4444",
  "#8b5cf6",
  "#ec4899",
  "#64748b",
  "#84cc16",
];

function buildParameterChart(info) {
  const { parameters, snapshots } = info;
  const iterations = [0, ...snapshots.map((snapshot) => snapshot.iteration)];

  const datasets = parameters.features.map((feature, index) => ({
    label: feature.label,
    data: [parameters.initial.weights[index], ...snapshots.map((snapshot) => snapshot.weights_after[index])],
    borderColor: PARAM_COLORS[index % PARAM_COLORS.length],
    backgroundColor: PARAM_COLORS[index % PARAM_COLORS.length],
    borderWidth: 1.8,
    pointRadius: 0,
    pointHoverRadius: 3,
    tension: 0.2,
    hidden: feature.kind !== "numeric",
    yAxisID: "y",
  }));

  datasets.push({
    label: "Bias (b)",
    data: [parameters.initial.bias, ...snapshots.map((snapshot) => snapshot.bias_after)],
    borderColor: "#0f172a",
    backgroundColor: "#0f172a",
    borderWidth: 2.2,
    pointRadius: 0,
    pointHoverRadius: 3,
    tension: 0.2,
    yAxisID: "bias",
  });

  state.charts.parameters = new Chart($("param-chart"), {
    type: "line",
    data: { labels: iterations, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "bottom",
          labels: { boxWidth: 14, boxHeight: 2, padding: 10, font: { size: 10 } },
        },
        tooltip: {
          callbacks: {
            title: (items) => `Iteration ${fmtInt(items[0].label)}`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "Iteration", color: "#64748b", font: { size: 11, weight: "600" } },
          grid: { color: "#eef1f7" },
          border: { display: false },
          ticks: { maxTicksLimit: 7 },
        },
        y: {
          title: {
            display: true,
            text: "Weight (standardized)",
            color: "#64748b",
            font: { size: 11, weight: "600" },
          },
          grid: { color: "#eef1f7" },
          border: { display: false },
        },
        bias: {
          position: "right",
          title: {
            display: true,
            text: "Bias (b)",
            color: "#64748b",
            font: { size: 11, weight: "600" },
          },
          grid: { drawOnChartArea: false },
          border: { display: false },
          ticks: { maxTicksLimit: 6 },
        },
      },
    },
  });
}

function buildScatterChart(data) {
  const actual = data.test_predictions.actual;
  const predicted = data.test_predictions.predicted;
  const points = actual.map((value, index) => ({ x: value, y: predicted[index] }));

  const low = Math.min(...actual, ...predicted) - 3;
  const high = Math.max(...actual, ...predicted) + 3;

  state.charts.scatter = new Chart($("scatter-chart"), {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Test order",
          data: points,
          backgroundColor: "rgba(79, 70, 229, 0.45)",
          borderColor: "rgba(79, 70, 229, 0.85)",
          borderWidth: 1,
          pointRadius: 3.2,
          pointHoverRadius: 5,
        },
        {
          label: "Perfect prediction",
          type: "line",
          data: [
            { x: low, y: low },
            { x: high, y: high },
          ],
          borderColor: "#94a3b8",
          borderDash: [6, 5],
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { boxWidth: 10, boxHeight: 10, padding: 14, font: { size: 10.5 } },
        },
        tooltip: {
          callbacks: {
            label: (context) => {
              if (context.datasetIndex !== 0) return "Perfect prediction";
              const point = context.raw;
              return `Actual ${fmt(point.x, 1)} min · Predicted ${fmt(point.y, 1)} min`;
            },
          },
        },
      },
      scales: {
        x: {
          min: low,
          max: high,
          title: {
            display: true,
            text: "Actual delivery time (min)",
            color: "#64748b",
            font: { size: 11, weight: "600" },
          },
          grid: { color: "#eef1f7" },
          border: { display: false },
        },
        y: {
          min: low,
          max: high,
          title: {
            display: true,
            text: "Predicted delivery time (min)",
            color: "#64748b",
            font: { size: 11, weight: "600" },
          },
          grid: { color: "#eef1f7" },
          border: { display: false },
        },
      },
    },
  });
}

/* ------------------------------- Errors ------------------------------- */

function showLoadError(error) {
  const banner = $("load-error");
  banner.hidden = false;
  banner.textContent =
    `Could not load the trained model data (${error.message}). ` +
    `Start the API with "uvicorn backend.main:app" from the project root, then reload this page.`;
}
