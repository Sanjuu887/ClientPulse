/* Module 03 — Individual Churn Prediction Workspace */
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predictForm");
  const errorBox = document.getElementById("predictError");
  const submitBtn = document.getElementById("predictSubmit");
  let gaugeChart = null;
  let shapChart = null;

  const phoneEl = document.getElementById("pPhone");
  const multiEl = document.getElementById("pMultipleLines");
  const internetEl = document.getElementById("pInternet");
  const internetDepIds = [
    "pOnlineSecurity", "pOnlineBackup", "pDeviceProtection",
    "pTechSupport", "pStreamingTV", "pStreamingMovies",
  ];
  const tenureEl = document.getElementById("pTenure");
  const monthlyEl = document.getElementById("pMonthly");
  const totalEl = document.getElementById("pTotal");

  function syncDependentFields() {
    if (phoneEl.value === "No") {
      multiEl.value = "No phone service";
      multiEl.disabled = true;
    } else {
      multiEl.disabled = false;
      if (multiEl.value === "No phone service") multiEl.value = "No";
    }

    const noNet = internetEl.value === "No";
    internetDepIds.forEach((id) => {
      const el = document.getElementById(id);
      if (noNet) {
        el.value = "No internet service";
        el.disabled = true;
      } else {
        el.disabled = false;
        if (el.value === "No internet service") el.value = "No";
      }
    });
  }

  function autoEstimateTotal() {
    const t = Math.max(0, parseInt(tenureEl.value || "0", 10));
    const m = Math.max(0, parseFloat(monthlyEl.value || "0"));
    if (!Number.isNaN(t) && !Number.isNaN(m)) {
      totalEl.value = (t * m).toFixed(2);
    }
  }

  phoneEl.addEventListener("change", syncDependentFields);
  internetEl.addEventListener("change", syncDependentFields);
  tenureEl.addEventListener("change", autoEstimateTotal);
  monthlyEl.addEventListener("change", autoEstimateTotal);

  function applyPreset(preset) {
    Object.entries(preset).forEach(([id, val]) => {
      const el = document.getElementById(id);
      if (el) el.value = val;
    });
    syncDependentFields();
  }

  document.getElementById("presetHighRisk").addEventListener("click", () => {
    applyPreset({
      pCustomerID: "SAMPLE-RISK-01", pTenure: 2, pGender: "Female", pSenior: "No",
      pPartner: "No", pDependents: "No", pPhone: "Yes", pMultipleLines: "No",
      pInternet: "Fiber optic", pOnlineSecurity: "No", pOnlineBackup: "No",
      pDeviceProtection: "No", pTechSupport: "No", pStreamingTV: "Yes", pStreamingMovies: "Yes",
      pContract: "Month-to-month", pPaperless: "Yes", pPayment: "Electronic check",
      pMonthly: 95.40, pTotal: 190.80,
    });
    CP.toast("Loaded high-risk sample customer", "info");
  });

  document.getElementById("presetLowRisk").addEventListener("click", () => {
    applyPreset({
      pCustomerID: "SAMPLE-LOYAL-01", pTenure: 62, pGender: "Male", pSenior: "No",
      pPartner: "Yes", pDependents: "Yes", pPhone: "Yes", pMultipleLines: "Yes",
      pInternet: "DSL", pOnlineSecurity: "Yes", pOnlineBackup: "Yes",
      pDeviceProtection: "Yes", pTechSupport: "Yes", pStreamingTV: "No", pStreamingMovies: "No",
      pContract: "Two year", pPaperless: "No", pPayment: "Bank transfer (automatic)",
      pMonthly: 64.20, pTotal: 3980.40,
    });
    CP.toast("Loaded low-risk sample customer", "info");
  });

  function renderResult(data) {
    document.getElementById("predictEmptyState").style.display = "none";
    document.getElementById("predictOutputBody").style.display = "block";
    document.getElementById("predictExplainPanel").style.display = "block";
    document.getElementById("predictRetentionPanel").style.display = "block";

    const prob = Number(data.churn_probability);
    const P = CP.PALETTE;
    const color = data.risk_category === "High" ? P.danger : (data.risk_category === "Medium" ? P.warning : P.success);

    document.getElementById("predictModelMeta").textContent = `${data.model_name} (v${data.model_version})`;
    document.getElementById("resultRiskBadge").innerHTML = CP.riskBadge(data.risk_category);
    const probEl = document.getElementById("resultProbValue");
    probEl.textContent = CP.fmtPct(prob, 1);
    probEl.style.color = color;

    document.getElementById("resultPredClass").innerHTML =
      `Predicted Class: <strong style="color:${data.churn_prediction === "Yes" ? P.danger : P.success}">${data.churn_prediction === "Yes" ? "Likely to Churn" : "Likely to Stay"}</strong>`;
    document.getElementById("resultInterpretation").textContent = data.business_interpretation;
    document.getElementById("resultThreshold").textContent = `${Number(data.threshold_used).toFixed(1)}%`;
    document.getElementById("resultPredId").textContent = String(data.prediction_id || "").slice(0, 12);

    // Semi-circle Risk Gauge
    gaugeChart = CP.destroyChart(gaugeChart);
    gaugeChart = new Chart(document.getElementById("riskGaugeChart"), {
      type: "doughnut",
      data: {
        labels: ["Churn Risk", "Remaining"],
        datasets: [{
          data: [prob, Math.max(0, 100 - prob)],
          backgroundColor: [color, "rgba(145, 160, 174, 0.14)"],
          borderWidth: 0,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        rotation: -90,
        circumference: 180,
        cutout: "76%",
        plugins: { legend: { display: false }, tooltip: { enabled: false } },
      },
    });

    // Local SHAP / Feature Contribution Chart
    const exp = data.explanation || {};
    document.getElementById("explainMethodLabel").textContent = exp.method || "Local feature attribution";
    const contribs = (exp.contributions || []).slice(0, 8);
    shapChart = CP.destroyChart(shapChart);
    shapChart = new Chart(document.getElementById("localShapChart"), {
      type: "bar",
      data: {
        labels: contribs.map((x) => `${x.label}`),
        datasets: [{
          label: "Impact on Churn Log-Odds",
          data: contribs.map((x) => x.contribution),
          backgroundColor: contribs.map((x) => x.contribution >= 0 ? P.danger : P.teal),
          borderRadius: 4,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });

    const inc = (exp.increasing_factors || []).map((f) =>
      `<div class="factor-row"><div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">${CP.escapeHtml(f.value)}</span></div><div class="factor-delta up">+${Number(f.contribution).toFixed(3)}</div></div>`
    ).join("") || `<div class="form-hint">No strong upward drivers</div>`;
    const dec = (exp.decreasing_factors || []).map((f) =>
      `<div class="factor-row"><div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">${CP.escapeHtml(f.value)}</span></div><div class="factor-delta down">${Number(f.contribution).toFixed(3)}</div></div>`
    ).join("") || `<div class="form-hint">No strong downward drivers</div>`;

    document.getElementById("factorBreakdownLists").innerHTML = `
      <div>
        <div class="field-label" style="color:var(--danger);margin-bottom:6px;">Increases Churn Risk</div>
        ${inc}
      </div>
      <div>
        <div class="field-label" style="color:var(--success);margin-bottom:6px;">Decreases Churn Risk</div>
        ${dec}
      </div>
    `;

    // Retention Actions
    const ret = data.retention || {};
    document.getElementById("retentionPriorityBadge").innerHTML = CP.priorityBadge(ret.priority);
    document.getElementById("retentionActionsList").innerHTML =
      (ret.suggested_actions || []).map((a) => `<li>${CP.escapeHtml(a)}</li>`).join("");
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorBox.style.display = "none";

    // Temporarily read disabled dependent selects cleanly
    const payload = {
      customerID: document.getElementById("pCustomerID").value.trim(),
      gender: document.getElementById("pGender").value,
      SeniorCitizen: document.getElementById("pSenior").value,
      Partner: document.getElementById("pPartner").value,
      Dependents: document.getElementById("pDependents").value,
      tenure: parseInt(tenureEl.value, 10),
      PhoneService: phoneEl.value,
      MultipleLines: multiEl.value,
      InternetService: internetEl.value,
      OnlineSecurity: document.getElementById("pOnlineSecurity").value,
      OnlineBackup: document.getElementById("pOnlineBackup").value,
      DeviceProtection: document.getElementById("pDeviceProtection").value,
      TechSupport: document.getElementById("pTechSupport").value,
      StreamingTV: document.getElementById("pStreamingTV").value,
      StreamingMovies: document.getElementById("pStreamingMovies").value,
      Contract: document.getElementById("pContract").value,
      PaperlessBilling: document.getElementById("pPaperless").value,
      PaymentMethod: document.getElementById("pPayment").value,
      MonthlyCharges: parseFloat(monthlyEl.value),
      TotalCharges: totalEl.value === "" ? null : parseFloat(totalEl.value),
    };

    submitBtn.disabled = true;
    submitBtn.textContent = "Scoring…";
    try {
      const data = await CP.apiFetch("/api/predict/", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderResult(data);
      CP.toast("Prediction completed and logged to history", "success");
    } catch (err) {
      let msg = err.message;
      if (err.data && err.data.details) {
        const parts = Object.entries(err.data.details).map(
          ([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`
        );
        msg = parts.join(" • ");
      }
      errorBox.textContent = msg;
      errorBox.style.display = "block";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Run Churn Prediction";
    }
  });

  form.addEventListener("reset", () => {
    setTimeout(() => {
      syncDependentFields();
      errorBox.style.display = "none";
    }, 0);
  });

  syncDependentFields();
});
