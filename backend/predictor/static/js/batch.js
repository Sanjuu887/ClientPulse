/* Module 08a — Batch CSV Prediction */
document.addEventListener("DOMContentLoaded", () => {
  const dropzone = document.getElementById("batchDropzone");
  const fileInput = document.getElementById("batchFileInput");
  const fileNameEl = document.getElementById("batchFileName");
  const submitBtn = document.getElementById("batchSubmitBtn");
  const driftOnlyBtn = document.getElementById("batchDriftOnlyBtn");
  const exportBtn = document.getElementById("batchExportBtn");
  const errBox = document.getElementById("batchError");

  let selectedFile = null;
  let lastResults = [];
  let driftChart = null;

  function setFile(file) {
    errBox.style.display = "none";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      errBox.textContent = "Invalid file type. Please select a .csv file.";
      errBox.style.display = "block";
      selectedFile = null;
      submitBtn.disabled = true;
      driftOnlyBtn.disabled = true;
      return;
    }
    selectedFile = file;
    fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    submitBtn.disabled = false;
    driftOnlyBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    setFile(e.dataTransfer.files[0]);
  });

  async function loadRecentJobs() {
    const tbody = document.getElementById("recentJobsTbody");
    try {
      const data = await CP.apiFetch("/api/batch/jobs/");
      if (!data.jobs.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="empty-state" style="padding:20px;">No batch jobs yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = data.jobs.slice(0, 8).map((j) => `
        <tr>
          <td>${CP.escapeHtml(j.filename)}<br><span class="form-hint">${new Date(j.created_at).toLocaleString()}</span></td>
          <td class="num">${j.processed_rows}/${j.total_rows}</td>
          <td class="num" style="color:${j.failed_rows > 0 ? "var(--danger)" : "var(--text-muted)"}">${j.failed_rows}</td>
          <td class="num" style="color:var(--warning);font-weight:600;">${j.high_risk_count}</td>
        </tr>
      `).join("");
    } catch (_) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-state">Unable to load jobs.</td></tr>`;
    }
  }

  submitBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    errBox.style.display = "none";
    submitBtn.disabled = true;
    submitBtn.textContent = "Processing CSV…";

    const fd = new FormData();
    fd.append("file", selectedFile);

    try {
      const data = await CP.apiFetch("/api/batch/predict/", { method: "POST", body: fd });
      renderResults(data);
      if (data.drift_report) renderDriftReport(data.drift_report);
      loadRecentJobs();
      CP.toast(`Processed ${data.processed_rows} rows (${data.failed_rows} failed validation)`, "success");
    } catch (err) {
      errBox.textContent = err.message;
      errBox.style.display = "block";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Run Batch Analysis";
    }
  });

  driftOnlyBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    errBox.style.display = "none";
    driftOnlyBtn.disabled = true;
    driftOnlyBtn.textContent = "Checking Drift…";
    const fd = new FormData();
    fd.append("file", selectedFile);
    try {
      const report = await CP.apiFetch("/api/batch/drift/", { method: "POST", body: fd });
      renderDriftReport(report);
      CP.toast(`Drift check complete: ${report.overall_status}`, "info");
    } catch (err) {
      errBox.textContent = err.message;
      errBox.style.display = "block";
    } finally {
      driftOnlyBtn.disabled = false;
      driftOnlyBtn.textContent = "Check Data Drift Only";
    }
  });

  function driftBadge(status) {
    if (status === "High Drift") return `<span class="badge badge-high">High Drift</span>`;
    if (status === "Moderate Drift") return `<span class="badge badge-medium">Moderate Drift</span>`;
    return `<span class="badge badge-low">Low Drift</span>`;
  }

  function renderDriftChart(feat) {
    if (!feat || !feat.distribution) return;
    document.getElementById("driftChartTitle").textContent = `${feat.label} (PSI: ${feat.psi.toFixed(4)})`;
    document.getElementById("driftChartSubtitle").textContent =
      `Status: ${feat.status} • Training baseline vs uploaded batch share (%)`;
    const P = CP.PALETTE;
    driftChart = CP.destroyChart(driftChart);
    driftChart = new Chart(document.getElementById("chartDriftCompare"), {
      type: "bar",
      data: {
        labels: feat.distribution.map((d) => d.label),
        datasets: [
          { label: "Training Baseline %", data: feat.distribution.map((d) => d.train_pct), backgroundColor: P.teal, borderRadius: 4 },
          { label: "Uploaded Batch %", data: feat.distribution.map((d) => d.batch_pct), backgroundColor: P.gold, borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom" } },
        scales: { y: { ticks: { callback: (v) => `${v}%` }, title: { display: true, text: "Share of Customers (%)" } } },
      },
    });
  }

  function renderDriftReport(report) {
    document.getElementById("batchDriftSection").style.display = "block";
    const statusEl = document.getElementById("dOverallStatus");
    statusEl.textContent = report.overall_status;
    statusEl.style.color = report.overall_status === "High Drift" ? "var(--danger)" : (report.overall_status === "Moderate Drift" ? "var(--warning)" : "var(--success)");
    document.getElementById("dBatchRowsFoot").textContent =
      `${CP.fmtNum(report.batch_rows)} uploaded vs ${CP.fmtNum(report.training_rows)} train rows`;
    document.getElementById("dPsiStats").textContent = `${report.avg_psi.toFixed(3)} / ${report.max_psi.toFixed(3)}`;
    document.getElementById("dCounts").innerHTML =
      `<span style="color:var(--success)">${report.counts.low_drift}</span> / ` +
      `<span style="color:var(--warning)">${report.counts.moderate_drift}</span> / ` +
      `<span style="color:var(--danger)">${report.counts.high_drift}</span>`;
    document.getElementById("dUnseen").textContent = CP.fmtNum(report.unseen_categories_count || 0);

    const warn = document.getElementById("driftSmallSampleWarn");
    if (report.small_sample_warning) {
      warn.textContent = report.small_sample_warning;
      warn.style.display = "block";
    } else {
      warn.style.display = "none";
    }

    const feats = report.features || [];
    const tbody = document.getElementById("driftTbody");
    tbody.innerHTML = feats.map((f, idx) => `
      <tr class="clickable" data-idx="${idx}">
        <td style="color:var(--text-primary);font-weight:600;">${CP.escapeHtml(f.label)}</td>
        <td><span class="badge badge-muted">${CP.escapeHtml(f.type)}</span></td>
        <td class="num mono" style="font-weight:700;">${f.psi.toFixed(4)}</td>
        <td>${driftBadge(f.status)}</td>
        <td class="form-hint">${CP.escapeHtml(f.train_summary)}</td>
        <td class="form-hint">${CP.escapeHtml(f.batch_summary)}${f.unseen_categories.length ? ` <span style="color:var(--danger)">(unseen: ${CP.escapeHtml(f.unseen_categories.join(", "))})</span>` : ""}</td>
        <td class="num mono">${f.missing_pct.toFixed(1)}%</td>
      </tr>
    `).join("");

    tbody.querySelectorAll("tr.clickable").forEach((tr) => {
      tr.addEventListener("click", () => renderDriftChart(feats[parseInt(tr.dataset.idx, 10)]));
    });
    if (feats.length) renderDriftChart(feats[0]);
  }

  function renderResults(data) {
    document.getElementById("batchResultsSection").style.display = "block";
    document.getElementById("bProcessed").textContent = CP.fmtNum(data.processed_rows);
    document.getElementById("bFailedFoot").textContent = `${data.failed_rows} failed validation`;
    document.getElementById("bChurners").textContent = CP.fmtNum(data.summary.predicted_churners);
    document.getElementById("bNonChurners").textContent = CP.fmtNum(data.summary.predicted_non_churners);
    document.getElementById("bHigh").textContent = CP.fmtNum(data.summary.high_risk);
    document.getElementById("bMedLow").textContent = `${CP.fmtNum(data.summary.medium_risk)} / ${CP.fmtNum(data.summary.low_risk)}`;

    const invPanel = document.getElementById("batchInvalidPanel");
    const invTbody = document.getElementById("batchInvalidTbody");
    if (data.invalid_rows && data.invalid_rows.length) {
      invPanel.style.display = "block";
      invTbody.innerHTML = data.invalid_rows.map((r) => `
        <tr>
          <td class="mono">${r.row_number}</td>
          <td class="mono">${CP.escapeHtml(r.customer_id)}</td>
          <td style="color:var(--danger);">${CP.escapeHtml(r.errors.join(" • "))}</td>
        </tr>
      `).join("");
    } else {
      invPanel.style.display = "none";
    }

    lastResults = data.results || [];
    exportBtn.style.display = lastResults.length ? "inline-flex" : "none";
    document.getElementById("bResultsSubtitle").textContent =
      `Batch ${data.batch_id ? data.batch_id.slice(0, 8) : "—"} • ${data.model_name || ""} • Threshold ${data.threshold_used ? (data.threshold_used * 100).toFixed(0) + "%" : "—"}`;

    const resTbody = document.getElementById("batchResultsTbody");
    if (!lastResults.length) {
      resTbody.innerHTML = `<tr><td colspan="9" class="empty-state">No valid rows were scored. Review the validation errors above.</td></tr>`;
      return;
    }

    resTbody.innerHTML = lastResults.map((r) => `
      <tr>
        <td class="mono">${r.row_number}</td>
        <td class="mono" style="color:var(--accent-primary);">${CP.escapeHtml(r.customer_id)}</td>
        <td class="num">${r.tenure} mo</td>
        <td>${CP.escapeHtml(r.contract)}</td>
        <td>${CP.escapeHtml(r.payment_method)}</td>
        <td class="num">${CP.fmtCurrency(r.monthly_charges, 2)}</td>
        <td class="num" style="font-weight:600;color:var(--text-primary);">${CP.fmtPct(r.churn_probability, 1)}</td>
        <td>${CP.churnBadge(r.predicted_churn, false)}</td>
        <td>${CP.riskBadge(r.risk_category)}</td>
      </tr>
    `).join("");
  }

  exportBtn.addEventListener("click", () => {
    if (!lastResults.length) return;
    const rows = [
      ["Row", "CustomerID", "Tenure", "Contract", "PaymentMethod", "MonthlyCharges", "TotalCharges", "ChurnProbabilityPct", "PredictedChurn", "RiskCategory"],
      ...lastResults.map((r) => [
        r.row_number, r.customer_id, r.tenure, r.contract, r.payment_method,
        r.monthly_charges, r.total_charges, r.churn_probability, r.predicted_churn, r.risk_category,
      ]),
    ];
    CP.downloadCsv("clientpulse_batch_predictions.csv", rows);
  });

  loadRecentJobs();
});
