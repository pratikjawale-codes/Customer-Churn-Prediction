const form = document.querySelector("#customer-form");
const statusText = document.querySelector("#service-status");
const statusDot = document.querySelector("#status-dot");
const predictButton = document.querySelector("#predict-button");
const emptyState = document.querySelector("#empty-state");
const resultState = document.querySelector("#result-state");
const errorBox = document.querySelector("#form-error");

async function updateServiceStatus() {
  try {
    const response = await fetch("/health");
    const health = await response.json();
    const ready = response.ok && health.status === "healthy";
    statusText.textContent = ready ? "Model ready" : "Train model to begin";
    statusDot.classList.toggle("ready", ready);
    statusDot.classList.toggle("offline", !response.ok);
  } catch {
    statusText.textContent = "Service unavailable";
    statusDot.classList.add("offline");
  }
}

function updateDependentServices() {
  const internet = form.elements.InternetService.value;
  const dependentFields = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
  ];
  for (const name of dependentFields) {
    const field = form.elements[name];
    if (internet === "No") field.value = "No internet service";
    else if (field.value === "No internet service") field.value = "No";
  }

  const multipleLines = form.elements.MultipleLines;
  if (form.elements.PhoneService.value === "No") multipleLines.value = "No phone service";
  else if (multipleLines.value === "No phone service") multipleLines.value = "No";
}

form.elements.InternetService.addEventListener("change", updateDependentServices);
form.elements.PhoneService.addEventListener("change", updateDependentServices);
updateDependentServices();
updateServiceStatus();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  predictButton.disabled = true;
  predictButton.querySelector("span:first-child").textContent = "Reading profile…";

  const profile = Object.fromEntries(new FormData(form).entries());
  profile.SeniorCitizen = Number(profile.SeniorCitizen);
  profile.tenure = Number(profile.tenure);
  profile.MonthlyCharges = Number(profile.MonthlyCharges);
  profile.TotalCharges = Number(profile.TotalCharges);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Prediction could not be completed.");

    const prediction = payload.predictions[0];
    const percentage = Math.round(prediction.churn_probability * 100);
    const riskClass = prediction.risk_level.split(" ")[0].toLowerCase();
    document.querySelector("#score").textContent = `${percentage}%`;
    document.querySelector("#risk-label").textContent = prediction.risk_level;
    document.querySelector("#risk-label").className = `risk-label ${riskClass}`;
    document.querySelector("#probability-bar").style.width = `${percentage}%`;
    document.querySelector("#probability-bar").dataset.risk = riskClass;
    document.querySelector("#probability-meter").setAttribute("aria-valuenow", percentage);
    document.querySelector("#prediction-copy").textContent =
      `The model predicts ${prediction.churn_prediction.toLowerCase()} churn for this profile.`;
    const driversEl = document.querySelector("#risk-drivers");
    if (driversEl && Array.isArray(prediction.top_risk_factors)) {
      driversEl.innerHTML = prediction.top_risk_factors
        .map((d) => `<span class="driver-pill">${d}</span>`)
        .join("");
    }
    document.querySelector("#recommendation-text").textContent = prediction.recommended_action;
    document.querySelector("#customer-ref").textContent = prediction.customerID;
    emptyState.hidden = true;
    resultState.hidden = false;
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    predictButton.disabled = false;
    predictButton.querySelector("span:first-child").textContent = "Reveal churn outlook";
  }
});

async function loadModelTelemetry() {
  try {
    const r = await fetch("/metrics");
    if (!r.ok) return;
    const m = await r.json();
    const tm = m.test_metrics || {};
    document.querySelector("#tele-model").textContent = m.best_model || "—";
    document.querySelector("#tele-auc").textContent = tm.roc_auc != null ? tm.roc_auc : "—";
    document.querySelector("#tele-acc").textContent = tm.accuracy != null ? `${Math.round(tm.accuracy * 100)}%` : "—";
    document.querySelector("#tele-f1").textContent = tm.f1_score != null ? tm.f1_score : "—";
    const listEl = document.querySelector("#top-features-list");
    if (listEl && Array.isArray(m.top_features)) {
      listEl.innerHTML = m.top_features.slice(0, 5)
        .map((f) => `<span class="driver-pill">${f.feature} (${Math.round(f.importance * 100)}%)</span>`)
        .join("");
    }
  } catch {}
}
loadModelTelemetry();

let lastBatchResults = [];
const batchBtn = document.querySelector("#batch-score-btn");
const batchExportBtn = document.querySelector("#batch-export-btn");
const batchStatus = document.querySelector("#batch-status");
if (batchBtn) {
  batchBtn.addEventListener("click", async () => {
    const file = document.querySelector("#csv-file")?.files?.[0];
    if (!file) { batchStatus.textContent = "Select a CSV file first."; return; }
    batchStatus.textContent = "Scoring CSV…";
    batchExportBtn.hidden = true;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await fetch("/predict-csv", { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || "Batch scoring failed.");
      lastBatchResults = d.predictions || [];
      const high = lastBatchResults.filter((x) => x.risk_level === "High Risk").length;
      batchStatus.textContent = `Scored ${d.predictions_count} customers (${high} High Risk).`;
      if (lastBatchResults.length) batchExportBtn.hidden = false;
    } catch (err) {
      batchStatus.textContent = err.message;
    }
  });
}
if (batchExportBtn) {
  batchExportBtn.addEventListener("click", () => {
    const rows = [["customerID", "churn_prediction", "churn_probability", "risk_level", "recommended_action"]];
    lastBatchResults.forEach((p) => rows.push([p.customerID, p.churn_prediction, p.churn_probability, p.risk_level, `"${p.recommended_action}"`]));
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "churn_predictions.csv";
    a.click();
  });
}
