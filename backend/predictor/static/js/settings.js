/* Settings & System Info */
document.addEventListener("DOMContentLoaded", () => {
  async function loadSettings() {
    try {
      const data = await CP.apiFetch("/api/settings/");
      const m = data.model_metadata || {};
      const ds = data.dataset_report || {};
      const rt = data.risk_thresholds || {};
      const bl = data.batch_limits || {};

      const badge = document.getElementById("sHealthBadge");
      badge.textContent = data.model_loaded ? "Model Healthy" : "Degraded";
      badge.className = `badge ${data.model_loaded ? "badge-success" : "badge-danger"}`;

      document.getElementById("sModelMetaBody").innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-key">Selected Model</div><div class="kv-val">${CP.escapeHtml(m.model_name || "—")}</div></div>
          <div class="kv-item"><div class="kv-key">Version</div><div class="kv-val mono">${CP.escapeHtml(m.model_version || "—")}</div></div>
          <div class="kv-item"><div class="kv-key">Training Date (UTC)</div><div class="kv-val mono" style="font-size:11.5px;">${CP.escapeHtml(m.training_date || "—")}</div></div>
          <div class="kv-item"><div class="kv-key">Classification Threshold</div><div class="kv-val mono">${m.selected_threshold !== undefined ? Number(m.selected_threshold).toFixed(2) : "—"}</div></div>
          <div class="kv-item"><div class="kv-key">Input Features</div><div class="kv-val">${(m.feature_list || []).length} features</div></div>
          <div class="kv-item"><div class="kv-key">Scikit-learn Version</div><div class="kv-val mono">${CP.escapeHtml(m.sklearn_version || "—")}</div></div>
        </div>
        <div style="margin-top:12px;" class="kv-item">
          <div class="kv-key">Selection Criterion</div>
          <div class="kv-val" style="font-size:12.5px;">${CP.escapeHtml(m.selection_method || "—")}</div>
        </div>
      `;

      document.getElementById("sConfigBody").innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-key">Low Risk Cutoff</div><div class="kv-val mono">&lt; ${(Number(rt.low_max) * 100).toFixed(0)}%</div></div>
          <div class="kv-item"><div class="kv-key">Medium Risk Cutoff</div><div class="kv-val mono">${(Number(rt.low_max) * 100).toFixed(0)}% – ${(Number(rt.medium_max) * 100).toFixed(0)}%</div></div>
          <div class="kv-item"><div class="kv-key">High Risk Cutoff</div><div class="kv-val mono">&ge; ${(Number(rt.medium_max) * 100).toFixed(0)}%</div></div>
          <div class="kv-item"><div class="kv-key">Batch Upload Limit</div><div class="kv-val">${bl.max_upload_mb} MB / ${CP.fmtNum(bl.max_rows)} rows</div></div>
        </div>
        <p class="form-hint" style="margin-top:12px;">
          Override risk tiers via environment variables <code>RISK_LOW_MAX</code> and <code>RISK_MEDIUM_MAX</code>,
          then restart the Django process.
        </p>
      `;

      document.getElementById("sDatasetBody").innerHTML = `
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-key">Source File</div><div class="kv-val mono">${CP.escapeHtml(ds.dataset_path || "telco_churn.csv")}</div></div>
          <div class="kv-item"><div class="kv-key">Clean / Raw Rows</div><div class="kv-val">${CP.fmtNum(ds.clean_rows)} / ${CP.fmtNum(ds.raw_rows)}</div></div>
          <div class="kv-item"><div class="kv-key">Historical Churn Rate</div><div class="kv-val" style="color:var(--danger);">${CP.fmtPct(ds.churn_rate_pct, 2)}</div></div>
          <div class="kv-item"><div class="kv-key">Blank TotalCharges Coerced</div><div class="kv-val">${CP.fmtNum(ds.missing_total_charges_coerced)}</div></div>
          <div class="kv-item"><div class="kv-key">Duplicate IDs Removed</div><div class="kv-val">${CP.fmtNum(ds.duplicate_ids_removed)}</div></div>
          <div class="kv-item"><div class="kv-key">Model Predictor Count</div><div class="kv-val">${CP.fmtNum(ds.feature_count)}</div></div>
        </div>
      `;

      document.getElementById("sLimitationsList").innerHTML =
        (data.limitations || []).map((l) => `<li>${CP.escapeHtml(l)}</li>`).join("");
    } catch (err) {
      CP.toast(`Failed to load settings: ${err.message}`, "error");
    }
  }

  document.getElementById("sCheckHealthBtn").addEventListener("click", async () => {
    try {
      const res = await CP.apiFetch("/health/");
      CP.toast(`Health: ${res.status} • Model: ${res.model_name} (${res.dataset_rows} rows)`, "success");
    } catch (err) {
      CP.toast(`Health check error: ${err.message}`, "error");
    }
  });

  loadSettings();
});
