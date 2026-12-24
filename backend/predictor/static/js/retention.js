/* Module 07 — Retention Insights */
document.addEventListener("DOMContentLoaded", () => {
  const state = {
    page: 1,
    page_size: 20,
    risk_category: "High",
    priority: "all",
    search: "",
  };

  async function loadRetention() {
    const qs = new URLSearchParams();
    Object.entries(state).forEach(([k, v]) => {
      if (v && v !== "all") qs.set(k, v);
    });
    const tbody = document.getElementById("retentionTbody");
    try {
      const data = await CP.apiFetch(`/api/retention/?${qs.toString()}`);
      const s = data.summary;
      document.getElementById("rCritical").textContent = CP.fmtNum(s.critical_priority_count);
      document.getElementById("rHigh").textContent = CP.fmtNum(s.high_risk_count);
      document.getElementById("rMedium").textContent = CP.fmtNum(s.medium_risk_count);
      document.getElementById("rCharges").textContent = CP.fmtCurrency(s.high_risk_monthly_charges);
      document.getElementById("rCountLabel").textContent = `${CP.fmtNum(data.total)} prioritized customer accounts`;

      const start = data.total === 0 ? 0 : (data.page - 1) * data.page_size + 1;
      const end = Math.min(data.total, data.page * data.page_size);
      document.getElementById("rRangeLabel").textContent = `Showing ${CP.fmtNum(start)}–${CP.fmtNum(end)} of ${CP.fmtNum(data.total)}`;

      if (!data.results.length) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No customers match this filter.</td></tr>`;
      } else {
        const rowMap = {};
        data.results.forEach((r) => { rowMap[r.customer_id] = r; });

        tbody.innerHTML = data.results.map((r) => {
          const allFactors = r.contributing_factors || [];
          const visible = allFactors.slice(0, 2);
          const extraCount = Math.max(0, allFactors.length - 2);
          return `
            <tr class="clickable" data-id="${CP.escapeHtml(r.customer_id)}">
              <td>
                <span class="mono" style="color:var(--accent-primary);font-weight:600;">${CP.escapeHtml(r.customer_id)}</span>
                <div class="form-hint">${r.tenure} mo • ${CP.escapeHtml(r.contract)} • ${CP.fmtCurrency(r.monthly_charges, 2)}/mo</div>
              </td>
              <td class="num" style="font-weight:700;color:var(--text-primary);">${CP.fmtPct(r.predicted_churn_probability, 1)}</td>
              <td>${CP.riskBadge(r.risk_category)}</td>
              <td>${CP.priorityBadge(r.priority)}</td>
              <td>
                <div style="display:flex;flex-wrap:wrap;gap:4px;align-items:center;">
                  ${visible.map((f) => `<span class="badge badge-muted" style="font-weight:500;">${CP.escapeHtml(f)}</span>`).join("")}
                  ${extraCount > 0 ? `<span class="badge badge-teal" style="font-weight:600;">+${extraCount} more</span>` : ""}
                </div>
              </td>
              <td style="color:var(--text-primary);">${CP.escapeHtml(r.primary_action)}</td>
            </tr>
          `;
        }).join("");

        tbody.querySelectorAll("tr.clickable").forEach((tr) => {
          tr.addEventListener("click", () => {
            const r = rowMap[tr.dataset.id];
            if (!r) return;
            const factorsHtml = (r.contributing_factors || [])
              .map((f) => `<span class="badge badge-muted" style="font-weight:500;">${CP.escapeHtml(f)}</span>`).join("");
            const actionsHtml = (r.suggested_actions || [])
              .map((a) => `<li>${CP.escapeHtml(a)}</li>`).join("");
            CP.openDrawer(`Retention Review — ${r.customer_id}`, `
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:16px;">
                <div>
                  <div class="form-hint">Predicted Churn Probability</div>
                  <div style="font-size:28px;font-weight:700;color:var(--text-primary);">${CP.fmtPct(r.predicted_churn_probability, 1)}</div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">
                  ${CP.priorityBadge(r.priority)}
                  ${CP.riskBadge(r.risk_category)}
                </div>
              </div>
              <div class="kv-grid" style="margin-bottom:18px;">
                <div class="kv-item"><div class="kv-key">Tenure</div><div class="kv-val">${r.tenure} months</div></div>
                <div class="kv-item"><div class="kv-key">Contract</div><div class="kv-val">${CP.escapeHtml(r.contract)}</div></div>
                <div class="kv-item"><div class="kv-key">Monthly Charges</div><div class="kv-val">${CP.fmtCurrency(r.monthly_charges, 2)}</div></div>
                <div class="kv-item"><div class="kv-key">Payment Method</div><div class="kv-val">${CP.escapeHtml(r.payment_method)}</div></div>
              </div>
              <h4 class="panel-title" style="margin-bottom:8px;">All Triggered Risk Factors</h4>
              <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:18px;">${factorsHtml}</div>
              <h4 class="panel-title" style="margin-bottom:6px;">Suggested Actions for Human Review</h4>
              <ul class="action-list">${actionsHtml}</ul>
              <div class="callout callout-gold" style="margin-top:18px;">
                These are rule-based suggestions for human review — not automated retention actions or guaranteed outcomes.
              </div>
            `);
          });
        });
      }

      CP.renderPagination(
        document.getElementById("rPagination"),
        data.page,
        data.total_pages,
        (nextPage) => {
          state.page = nextPage;
          loadRetention();
        }
      );
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">Error: ${CP.escapeHtml(err.message)}</td></tr>`;
    }
  }

  document.getElementById("rSearch").addEventListener("input", CP.debounce((e) => {
    state.search = e.target.value.trim();
    state.page = 1;
    loadRetention();
  }, 300));

  document.getElementById("rRiskFilter").addEventListener("change", (e) => {
    state.risk_category = e.target.value;
    state.page = 1;
    loadRetention();
  });

  document.getElementById("rPriorityFilter").addEventListener("change", (e) => {
    state.priority = e.target.value;
    state.page = 1;
    loadRetention();
  });

  document.getElementById("rExportBtn").addEventListener("click", () => {
    const qs = new URLSearchParams({
      risk_category: state.risk_category,
      priority: state.priority,
    });
    window.location.href = `/api/retention/export/?${qs.toString()}`;
  });

  let upliftScatter = null;
  let upliftDecileChart = null;

  async function loadUplift() {
    try {
      const data = await CP.apiFetch("/api/retention/uplift/");
      const colors = {
        "Persuadables": "#16B8A6",
        "Sure Things": "#42B883",
        "Lost Causes": "#E36C73",
        "Sleeping Dogs": "#D4AF70",
      };

      document.getElementById("upliftGroupCards").innerHTML = (data.groups || []).map((g) => `
        <div class="kpi-card" style="border-top:3px solid ${colors[g.group] || "#91A0AE"};">
          <div class="kpi-label">${CP.escapeHtml(g.group)} (Simulated)</div>
          <div class="kpi-value" style="color:${colors[g.group] || "var(--text-primary)"};font-size:23px;">${CP.fmtNum(g.count)} <span style="font-size:13px;color:var(--text-muted);">(${g.share_pct}%)</span></div>
          <div class="kpi-foot" style="flex-direction:column;align-items:flex-start;gap:2px;">
            <span>Avg Est. CATE: <strong class="mono">${g.avg_est_cate_pct >= 0 ? "+" : ""}${g.avg_est_cate_pct.toFixed(2)} pp</strong></span>
            <span>Baseline churn risk: ${g.avg_control_churn_prob_pct}%</span>
          </div>
          <p class="form-hint" style="margin:4px 0 0;font-size:11.5px;">${CP.escapeHtml(g.recommendation)}</p>
        </div>
      `).join("");

      const m = data.metrics || {};
      document.getElementById("upliftMetricsSub").textContent =
        `Out-of-sample simulated test (${data.test_rows} rows) • Est. ATE ${m.estimated_ate_pct}% vs Obs. ${m.observed_test_ate_pct}% • Corr(CATE, true sim HTE) = ${m.cate_vs_true_hte_corr}`;

      const pts = data.scatter_points || [];
      upliftScatter = CP.destroyChart(upliftScatter);
      upliftScatter = new Chart(document.getElementById("chartUpliftScatter"), {
        type: "scatter",
        data: {
          datasets: ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"].map((g) => ({
            label: g,
            data: pts.filter((p) => p.group === g).map((p) => ({ x: p.churn_prob_pct, y: p.cate_pct, id: p.customer_id })),
            backgroundColor: colors[g] + "AA",
            pointRadius: 3.5,
          })),
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            x: { title: { display: true, text: "Baseline Churn Risk (%)" }, min: 0, max: 100 },
            y: { title: { display: true, text: "Est. Retention Uplift / CATE (pp)" } },
          },
        },
      });

      const decs = data.deciles || [];
      upliftDecileChart = CP.destroyChart(upliftDecileChart);
      upliftDecileChart = new Chart(document.getElementById("chartUpliftDeciles"), {
        type: "bar",
        data: {
          labels: decs.map((d) => `D${d.decile}`),
          datasets: [
            {
              label: "Observed Test Uplift (pp)",
              data: decs.map((d) => d.observed_uplift_pct),
              backgroundColor: decs.map((d) => (d.observed_uplift_pct >= 0 ? CP.PALETTE.teal : CP.PALETTE.danger)),
              borderRadius: 4,
            },
            {
              label: "Mean Predicted CATE (pp)",
              data: decs.map((d) => d.mean_predicted_cate_pct),
              type: "line",
              borderColor: CP.PALETTE.gold,
              backgroundColor: CP.PALETTE.gold,
              borderWidth: 2,
              tension: 0.2,
              pointRadius: 3.5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: { y: { title: { display: true, text: "Retention Uplift (percentage points)" } } },
        },
      });

      document.getElementById("upliftAssumptionsList").innerHTML =
        (data.assumptions || []).map((a) => `<li>${CP.escapeHtml(a)}</li>`).join("");
    } catch (err) {
      document.getElementById("upliftGroupCards").innerHTML =
        `<div class="callout callout-danger" style="grid-column:1/-1;">Simulated uplift data unavailable: ${CP.escapeHtml(err.message)}</div>`;
    }
  }

  loadRetention();
  loadUplift();
});
