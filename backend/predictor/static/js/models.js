/* Module 05 — ML Model Performance Lab */
document.addEventListener("DOMContentLoaded", () => {
  const MODEL_COLORS = ["#16B8A6", "#D4AF70", "#5AA9E6", "#E36C73", "#9B87F5"];
  let compareChart = null;
  let rocChart = null;
  let prChart = null;
  let thresholdChart = null;
  let modelsData = {};
  let selectedModelName = "";

  async function loadPerformance() {
    try {
      const payload = await CP.apiFetch("/api/models/performance/");
      const comp = payload.comparison;
      const meta = payload.metadata;
      modelsData = comp.models || {};
      selectedModelName = comp.selected_model;

      const sel = modelsData[selectedModelName];
      document.getElementById("mlSelectedName").textContent = selectedModelName;
      document.getElementById("mlVersionMeta").textContent = `v${comp.model_version} • ${comp.training_date.slice(0, 10)}`;
      document.getElementById("mlThreshold").textContent = Number(sel.test.threshold).toFixed(2);
      document.getElementById("mlRecallF1").textContent =
        `${(sel.test.recall * 100).toFixed(1)}% / ${(sel.test.f1 * 100).toFixed(1)}%`;
      document.getElementById("mlRecallDefaultFoot").textContent =
        `Held-out test (1,409 rows) vs ${(sel.test.default_0_5_metrics.recall * 100).toFixed(1)}% @ 0.50`;
      document.getElementById("mlAucs").textContent =
        `${sel.test.roc_auc.toFixed(3)} / ${sel.test.pr_auc.toFixed(3)}`;
      document.getElementById("classReportSubtitle").textContent =
        `Held-out test set (1,409 rows) evaluated at the validation-selected cutoff of ${Number(sel.test.threshold).toFixed(2)} — matches the confusion matrix above.`;

      renderComparisonTable(modelsData, selectedModelName);
      renderMetricCompareChart(modelsData);
      renderRocAndPrCurves(modelsData);
      renderClassReport(sel.test.classification_report || {});

      const inspectSel = document.getElementById("modelInspectSelect");
      const names = Object.keys(modelsData);
      inspectSel.innerHTML = names.map((n) => `<option value="${CP.escapeHtml(n)}" ${n === selectedModelName ? "selected" : ""}>${CP.escapeHtml(n)}${n === selectedModelName ? " (Selected)" : ""}</option>`).join("");
      inspectSel.addEventListener("change", () => inspectModel(inspectSel.value));

      inspectModel(selectedModelName);
    } catch (err) {
      CP.toast(`Failed to load model performance: ${err.message}`, "error");
    }
  }

  function renderComparisonTable(models, bestName) {
    const sorted = Object.values(models).sort((a, b) => b.selection_score - a.selection_score);
    document.getElementById("modelComparisonTbody").innerHTML = sorted.map((m) => {
      const isBest = m.model_name === bestName;
      return `
        <tr style="${isBest ? "background:rgba(22,184,166,0.08);" : ""}">
          <td style="color:var(--text-primary);font-weight:600;">
            ${CP.escapeHtml(m.model_name)}
            ${isBest ? `<span class="badge badge-teal" style="margin-left:6px;">Selected</span>` : ""}
          </td>
          <td class="num mono">${Number(m.test.threshold).toFixed(2)}</td>
          <td class="num mono">${m.cv.cv_pr_auc_mean.toFixed(4)}</td>
          <td class="num mono">${m.cv.cv_roc_auc_mean.toFixed(4)}</td>
          <td class="num mono">${(m.test.accuracy * 100).toFixed(1)}%</td>
          <td class="num mono">${(m.test.precision * 100).toFixed(1)}%</td>
          <td class="num mono" style="color:var(--accent-primary);font-weight:600;">${(m.test.recall * 100).toFixed(1)}%</td>
          <td class="num mono" style="color:var(--accent-secondary);font-weight:600;">${(m.test.f1 * 100).toFixed(1)}%</td>
          <td class="num mono">${m.test.roc_auc.toFixed(4)}</td>
          <td class="num mono">${m.test.pr_auc.toFixed(4)}</td>
          <td class="num mono" style="font-weight:700;color:var(--text-primary);">${m.selection_score.toFixed(4)}</td>
        </tr>
      `;
    }).join("");
  }

  function renderMetricCompareChart(models) {
    const list = Object.values(models);
    const P = CP.PALETTE;
    compareChart = CP.destroyChart(compareChart);
    compareChart = new Chart(document.getElementById("chartModelCompare"), {
      type: "bar",
      data: {
        labels: list.map((m) => m.model_name.replace("Logistic Regression", "Log. Reg.").replace("Random Forest", "Rand. Forest").replace("Decision Tree", "Dec. Tree")),
        datasets: [
          { label: "Recall", data: list.map((m) => m.test.recall), backgroundColor: P.teal, borderRadius: 4 },
          { label: "F1", data: list.map((m) => m.test.f1), backgroundColor: P.gold, borderRadius: 4 },
          { label: "PR-AUC", data: list.map((m) => m.test.pr_auc), backgroundColor: P.info, borderRadius: 4 },
          { label: "ROC-AUC", data: list.map((m) => m.test.roc_auc), backgroundColor: P.danger, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.0 } },
      },
    });
  }

  function renderRocAndPrCurves(models) {
    const list = Object.values(models);

    const shortName = (n) =>
      n.replace("Logistic Regression", "LogReg")
        .replace("Decision Tree", "DecTree")
        .replace("Random Forest", "RF")
        .replace("XGBoost", "XGB");

    rocChart = CP.destroyChart(rocChart);
    rocChart = new Chart(document.getElementById("chartRocCurves"), {
      type: "line",
      data: {
        datasets: [
          ...list.map((m, i) => ({
            label: `${shortName(m.model_name)} (${m.test.roc_auc.toFixed(3)})`,
            data: m.test.roc_curve,
            borderColor: MODEL_COLORS[i % MODEL_COLORS.length],
            borderWidth: m.model_name === selectedModelName ? 2.6 : 1.6,
            pointRadius: 0,
            fill: false,
            tension: 0.15,
          })),
          {
            label: "Random",
            data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
            borderColor: "rgba(145,160,174,0.45)",
            borderDash: [5, 5],
            borderWidth: 1,
            pointRadius: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { padding: 10 } } },
        scales: {
          x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate" } },
          y: { type: "linear", min: 0, max: 1, title: { display: true, text: "True Positive Rate" } },
        },
      },
    });

    prChart = CP.destroyChart(prChart);
    prChart = new Chart(document.getElementById("chartPrCurves"), {
      type: "line",
      data: {
        datasets: list.map((m, i) => ({
          label: `${shortName(m.model_name)} (${m.test.pr_auc.toFixed(3)})`,
          data: m.test.pr_curve,
          borderColor: MODEL_COLORS[i % MODEL_COLORS.length],
          borderWidth: m.model_name === selectedModelName ? 2.6 : 1.6,
          pointRadius: 0,
          fill: false,
          tension: 0.15,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { padding: 10 } } },
        scales: {
          x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Recall" } },
          y: { type: "linear", min: 0, max: 1, title: { display: true, text: "Precision" } },
        },
      },
    });
  }

  function inspectModel(name) {
    const m = modelsData[name];
    if (!m) return;

    const slider = document.getElementById("thresholdSlider");
    const optT = Number(m.test.threshold);
    slider.value = optT.toFixed(2);

    const curve = m.threshold_curve || [];

    function updateThresholdReadout(tVal) {
      document.getElementById("thresholdSliderVal").textContent = Number(tVal).toFixed(2);
      const nearest = curve.reduce((best, cur) =>
        Math.abs(cur.threshold - tVal) < Math.abs(best.threshold - tVal) ? cur : best, curve[0]
      );
      if (nearest) {
        document.getElementById("thPrec").textContent = `${(nearest.precision * 100).toFixed(1)}%`;
        document.getElementById("thRec").textContent = `${(nearest.recall * 100).toFixed(1)}%`;
        document.getElementById("thF1").textContent = `${(nearest.f1 * 100).toFixed(1)}%`;
        document.getElementById("thFlag").textContent = `${(nearest.flagged_rate * 100).toFixed(1)}%`;
      }
    }

    slider.oninput = () => updateThresholdReadout(parseFloat(slider.value));
    document.getElementById("resetThresholdBtn").onclick = () => {
      slider.value = optT.toFixed(2);
      updateThresholdReadout(optT);
    };
    updateThresholdReadout(optT);

    // Threshold tradeoff curve
    thresholdChart = CP.destroyChart(thresholdChart);
    thresholdChart = new Chart(document.getElementById("chartThresholdTradeoff"), {
      type: "line",
      data: {
        labels: curve.map((c) => c.threshold.toFixed(2)),
        datasets: [
          { label: "Precision", data: curve.map((c) => c.precision), borderColor: CP.PALETTE.info, pointRadius: 0, tension: 0.2 },
          { label: "Recall", data: curve.map((c) => c.recall), borderColor: CP.PALETTE.teal, pointRadius: 0, tension: 0.2 },
          { label: "F1", data: curve.map((c) => c.f1), borderColor: CP.PALETTE.gold, borderWidth: 2.4, pointRadius: 0, tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1 } },
      },
    });

    // Confusion Matrix
    const cm = m.test.confusion_matrix || [[0, 0], [0, 0]];
    document.getElementById("cmThresholdBadge").textContent = `cutoff = ${optT.toFixed(2)}`;
    document.getElementById("cmTestMetricsNote").textContent =
      `Test Recall: ${(m.test.recall * 100).toFixed(1)}% • Test Precision: ${(m.test.precision * 100).toFixed(1)}% • Test F1: ${(m.test.f1 * 100).toFixed(1)}%`;
    document.getElementById("confusionMatrixGrid").innerHTML = `
      <div></div>
      <div class="cm-axis">Pred: Retained</div>
      <div class="cm-axis">Pred: Churned</div>
      <div class="cm-axis">Actual: Retained</div>
      <div class="cm-cell" style="background:rgba(22,184,166,0.16);border-color:rgba(22,184,166,0.38);">
        <div class="cm-cell-val">${CP.fmtNum(cm[0][0])}</div>
        <div class="cm-cell-lbl">True Negative</div>
      </div>
      <div class="cm-cell" style="background:rgba(230,182,92,0.12);border-color:rgba(230,182,92,0.3);">
        <div class="cm-cell-val">${CP.fmtNum(cm[0][1])}</div>
        <div class="cm-cell-lbl">False Positive</div>
      </div>
      <div class="cm-axis">Actual: Churned</div>
      <div class="cm-cell" style="background:rgba(227,108,115,0.12);border-color:rgba(227,108,115,0.3);">
        <div class="cm-cell-val">${CP.fmtNum(cm[1][0])}</div>
        <div class="cm-cell-lbl">False Negative</div>
      </div>
      <div class="cm-cell" style="background:rgba(66,184,131,0.16);border-color:rgba(66,184,131,0.38);">
        <div class="cm-cell-val">${CP.fmtNum(cm[1][1])}</div>
        <div class="cm-cell-lbl">True Positive</div>
      </div>
    `;

    const params = m.cv.best_params || {};
    document.getElementById("bestParamsBox").innerHTML = `
      <div class="kv-item">
        <div class="kv-key">Tuned Hyperparameters (Class weight: ${CP.escapeHtml(m.cv.class_weighting)})</div>
        <div class="kv-val mono" style="font-size:11.5px;word-break:break-word;">${CP.escapeHtml(JSON.stringify(params))}</div>
      </div>
    `;
  }

  function renderClassReport(report) {
    const keys = ["Retained (No)", "Churned (Yes)", "macro avg", "weighted avg"];
    document.getElementById("classReportTbody").innerHTML = keys
      .filter((k) => report[k])
      .map((k) => {
        const r = report[k];
        return `
          <tr>
            <td style="color:var(--text-primary);font-weight:600;">${CP.escapeHtml(k)}</td>
            <td class="num mono">${Number(r.precision).toFixed(4)}</td>
            <td class="num mono">${Number(r.recall).toFixed(4)}</td>
            <td class="num mono">${Number(r["f1-score"]).toFixed(4)}</td>
            <td class="num mono">${Math.round(r.support)}</td>
          </tr>
        `;
      }).join("");
  }

  loadPerformance();
});
