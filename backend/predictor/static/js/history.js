/* Module 08b — Prediction History */
document.addEventListener("DOMContentLoaded", () => {
  const state = {
    page: 1,
    page_size: 20,
    search: "",
    prediction_type: "all",
    risk_category: "all",
    predicted_churn: "all",
    sort_by: "created_at",
    sort_dir: "desc",
  };

  async function loadHistory() {
    const qs = new URLSearchParams();
    Object.entries(state).forEach(([k, v]) => {
      if (v && v !== "all") qs.set(k, v);
    });
    const tbody = document.getElementById("historyTbody");
    try {
      const data = await CP.apiFetch(`/api/history/?${qs.toString()}`);
      const s = data.summary;
      document.getElementById("hTotal").textContent = CP.fmtNum(s.total_records);
      document.getElementById("hIndividual").textContent = CP.fmtNum(s.individual_count);
      document.getElementById("hBatch").textContent = CP.fmtNum(s.batch_count);
      document.getElementById("hHigh").textContent = CP.fmtNum(s.high_risk_count);

      const start = data.total === 0 ? 0 : (data.page - 1) * data.page_size + 1;
      const end = Math.min(data.total, data.page * data.page_size);
      document.getElementById("hRangeLabel").textContent = `Showing ${CP.fmtNum(start)}–${CP.fmtNum(end)} of ${CP.fmtNum(data.total)}`;

      if (!data.results.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="empty-state">No predictions logged yet. Run an individual or batch prediction to see records here.</td></tr>`;
      } else {
        tbody.innerHTML = data.results.map((r) => `
          <tr class="clickable" data-id="${CP.escapeHtml(r.prediction_id)}">
            <td class="mono">${CP.escapeHtml(new Date(r.created_at).toISOString().replace("T", " ").slice(0, 19))}</td>
            <td class="mono" style="color:var(--accent-primary);">${CP.escapeHtml(r.prediction_id.slice(0, 12))}</td>
            <td class="mono">${CP.escapeHtml(r.customer_id)}</td>
            <td><span class="badge ${r.prediction_type === "batch" ? "badge-gold" : "badge-teal"}">${CP.escapeHtml(r.prediction_type)}</span></td>
            <td class="num" style="font-weight:600;color:var(--text-primary);">${CP.fmtPct(r.churn_probability, 1)}</td>
            <td>${CP.churnBadge(r.predicted_churn, false)}</td>
            <td>${CP.riskBadge(r.risk_category)}</td>
            <td>${CP.escapeHtml(r.model_name)}</td>
          </tr>
        `).join("");

        tbody.querySelectorAll("tr.clickable").forEach((tr) => {
          tr.addEventListener("click", () => openDetail(tr.dataset.id));
        });
      }

      CP.renderPagination(
        document.getElementById("hPagination"),
        data.page,
        data.total_pages,
        (nextPage) => {
          state.page = nextPage;
          loadHistory();
        }
      );
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-state">Error: ${CP.escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function openDetail(id) {
    try {
      const r = await CP.apiFetch(`/api/history/${encodeURIComponent(id)}/`);
      const html = `
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-key">Prediction ID</div><div class="kv-val mono" style="font-size:11px;">${CP.escapeHtml(r.prediction_id)}</div></div>
          <div class="kv-item"><div class="kv-key">Customer ID</div><div class="kv-val mono">${CP.escapeHtml(r.customer_id)}</div></div>
          <div class="kv-item"><div class="kv-key">Probability</div><div class="kv-val">${CP.fmtPct(r.churn_probability, 2)}</div></div>
          <div class="kv-item"><div class="kv-key">Risk Category</div><div class="kv-val">${CP.riskBadge(r.risk_category)}</div></div>
          <div class="kv-item"><div class="kv-key">Predicted Class</div><div class="kv-val">${CP.churnBadge(r.predicted_churn, false)}</div></div>
          <div class="kv-item"><div class="kv-key">Type</div><div class="kv-val">${CP.escapeHtml(r.prediction_type)}</div></div>
          <div class="kv-item"><div class="kv-key">Model</div><div class="kv-val">${CP.escapeHtml(r.model_name)} (v${CP.escapeHtml(r.model_version)})</div></div>
          <div class="kv-item"><div class="kv-key">Threshold</div><div class="kv-val mono">${(Number(r.threshold_used) * 100).toFixed(1)}%</div></div>
        </div>
        <div style="margin-top:14px;">
          <div class="field-label" style="margin-bottom:6px;">Top Contributing Factors</div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;">
            ${(r.top_factors || []).map((f) => `<span class="badge badge-muted">${CP.escapeHtml(f)}</span>`).join("") || '<span class="form-hint">None recorded</span>'}
          </div>
        </div>
        <p class="form-hint" style="margin-top:14px;">Only non-sensitive prediction metadata is persisted in SQLite. Raw customer feature payloads are not stored.</p>
      `;
      CP.openModal("Prediction Record Detail", html);
    } catch (err) {
      CP.toast(err.message, "error");
    }
  }

  document.getElementById("hSearch").addEventListener("input", CP.debounce((e) => {
    state.search = e.target.value.trim();
    state.page = 1;
    loadHistory();
  }, 300));

  [
    ["hType", "prediction_type"],
    ["hRisk", "risk_category"],
    ["hPred", "predicted_churn"],
  ].forEach(([id, key]) => {
    document.getElementById(id).addEventListener("change", (e) => {
      state[key] = e.target.value;
      state.page = 1;
      loadHistory();
    });
  });

  document.querySelectorAll("th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.sort_by === col) state.sort_dir = state.sort_dir === "asc" ? "desc" : "asc";
      else { state.sort_by = col; state.sort_dir = "desc"; }
      state.page = 1;
      loadHistory();
    });
  });

  document.getElementById("hExportBtn").addEventListener("click", () => {
    const qs = new URLSearchParams();
    ["search", "prediction_type", "risk_category", "predicted_churn"].forEach((k) => {
      if (state[k] && state[k] !== "all") qs.set(k, state[k]);
    });
    window.location.href = `/api/history/export/?${qs.toString()}`;
  });

  loadHistory();
});
