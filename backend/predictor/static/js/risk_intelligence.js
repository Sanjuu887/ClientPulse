/* Module 04 — Risk Intelligence & Explainability */
document.addEventListener("DOMContentLoaded", () => {
  let globalChart = null;
  let summaryChart = null;
  let customerChart = null;

  async function loadExplainability() {
    try {
      const data = await CP.apiFetch("/api/explainability/");
      document.getElementById("expMethodText").textContent =
        `Right of 0 raises risk • Left of 0 lowers risk (${data.method}, ${data.sample_size} sampled test rows).`;
      const badge = document.getElementById("expMethodBadge");
      if (badge) badge.textContent = data.shap_available ? "SHAP Active" : "Attribution Fallback";

      renderGlobalImportance(data.global_importance || []);
      renderShapSummary(data.summary_points || []);
      renderFactorComparison(data.factor_comparison || []);
      renderCohorts(data.high_risk_cohort, data.low_risk_cohort);

      const sel = document.getElementById("expCustomerSelect");
      sel.innerHTML = `<option value="">Pick top high-risk customer…</option>` +
        (data.top_high_risk_customers || []).map((c) =>
          `<option value="${CP.escapeHtml(c.customer_id)}">${CP.escapeHtml(c.customer_id)} (${Number(c.probability).toFixed(1)}% • ${CP.escapeHtml(c.Contract)})</option>`
        ).join("");
    } catch (err) {
      CP.toast(`Explainability error: ${err.message}`, "error");
    }
  }

  function renderGlobalImportance(items) {
    const top = items.slice(0, 12);
    const P = CP.PALETTE;
    globalChart = CP.destroyChart(globalChart);
    globalChart = new Chart(document.getElementById("chartGlobalImportance"), {
      type: "bar",
      data: {
        labels: top.map((x) => x.label),
        datasets: [{
          label: "Mean |SHAP Value|",
          data: top.map((x) => x.importance),
          backgroundColor: P.teal,
          borderRadius: 5,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });
  }

  function renderShapSummary(points) {
    if (!points.length) return;
    const rankLabels = [];
    points.forEach((p) => { rankLabels[p.rank] = p.label; });

    const highPts = [];
    const lowPts = [];
    points.forEach((p, idx) => {
      const jitter = ((idx % 7) - 3) * 0.08;
      const point = { x: p.shap_value, y: p.rank + jitter, raw: p.raw_value, lbl: p.label };
      if (p.normalized_value >= 0.5) highPts.push(point);
      else lowPts.push(point);
    });

    summaryChart = CP.destroyChart(summaryChart);
    summaryChart = new Chart(document.getElementById("chartShapSummary"), {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Higher / Risk-side Value",
            data: highPts,
            backgroundColor: "rgba(227, 108, 115, 0.72)",
            pointRadius: 3.5,
          },
          {
            label: "Lower / Baseline Value",
            data: lowPts,
            backgroundColor: "rgba(22, 184, 166, 0.72)",
            pointRadius: 3.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "Impact on Churn Risk (← lowers risk | raises risk →)" } },
          y: {
            reverse: true,
            min: -0.7,
            max: rankLabels.length - 0.3,
            afterBuildTicks: (axis) => {
              axis.ticks = rankLabels.map((_, i) => ({ value: i }));
            },
            ticks: {
              autoSkip: false,
              callback: (v) => rankLabels[v] || "",
            },
          },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const raw = ctx.raw;
                return `${raw.lbl} (${raw.raw}): ${raw.x >= 0 ? "+" : ""}${raw.x.toFixed(3)}`;
              },
            },
          },
        },
      },
    });
  }

  function renderFactorComparison(rows) {
    const tbody = document.getElementById("factorComparisonTbody");
    tbody.innerHTML = rows.map((r) => {
      const diff = r.churned - r.retained;
      const fmt = (v) => r.unit === "$" ? CP.fmtCurrency(v, 2) : `${v}${r.unit === "mo" ? " mo" : "%"}`;
      const diffStr = r.unit === "$"
        ? `${diff >= 0 ? "+" : "-"}$${Math.abs(diff).toFixed(2)}`
        : `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}${r.unit === "mo" ? " mo" : " pp"}`;
      return `
        <tr>
          <td style="color:var(--text-primary);font-weight:500;">${CP.escapeHtml(r.metric)}</td>
          <td class="num" style="color:var(--danger);font-weight:600;">${fmt(r.churned)}</td>
          <td class="num" style="color:var(--success);font-weight:600;">${fmt(r.retained)}</td>
          <td class="num mono">${diffStr}</td>
        </tr>
      `;
    }).join("");
  }

  function renderCohorts(high, low) {
    const el = document.getElementById("cohortComparisonBody");
    const row = (label, hv, lv) => `
      <div class="factor-row">
        <div class="factor-name">${label}</div>
        <div class="mono" style="color:var(--danger);width:85px;text-align:right;">${hv}</div>
        <div class="mono" style="color:var(--success);width:85px;text-align:right;">${lv}</div>
      </div>`;
    el.innerHTML = `
      <div class="factor-row" style="border-bottom:1px solid var(--border-strong);font-weight:600;">
        <div class="factor-name" style="color:var(--text-muted);">Metric</div>
        <div style="width:85px;text-align:right;color:var(--danger);">High (${high.count})</div>
        <div style="width:85px;text-align:right;color:var(--success);">Low (${low.count})</div>
      </div>
      ${row("Avg Tenure", `${high.avg_tenure} mo`, `${low.avg_tenure} mo`)}
      ${row("Avg Monthly", CP.fmtCurrency(high.avg_monthly_charges, 2), CP.fmtCurrency(low.avg_monthly_charges, 2))}
      ${row("Month-to-Month", `${high.month_to_month_pct}%`, `${low.month_to_month_pct}%`)}
      ${row("Fiber Optic", `${high.fiber_optic_pct}%`, `${low.fiber_optic_pct}%`)}
      ${row("Electronic Check", `${high.electronic_check_pct}%`, `${low.electronic_check_pct}%`)}
      ${row("No Tech Support", `${high.no_tech_support_pct}%`, `${low.no_tech_support_pct}%`)}
      ${row("No Online Security", `${high.no_online_security_pct}%`, `${low.no_online_security_pct}%`)}
    `;
  }

  async function inspectCustomer(customerId) {
    const cid = (customerId || "").trim();
    if (!cid) return;
    const out = document.getElementById("expCustomerOutput");
    out.innerHTML = `<div class="loading-state"><div class="spinner"></div>Computing explanation for ${CP.escapeHtml(cid)}…</div>`;
    try {
      const data = await CP.apiFetch(`/api/customers/${encodeURIComponent(cid)}/`);
      const c = data.customer;
      const exp = data.explanation;
      const contribs = (exp.contributions || []).slice(0, 10);

      out.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
          <div>
            <span class="mono" style="font-size:15px;font-weight:700;color:var(--accent-primary);">${CP.escapeHtml(c.customer_id)}</span>
            <span style="margin-left:10px;">${CP.riskBadge(c.risk_category)}</span>
            <span class="form-hint" style="margin-left:10px;">Predicted: <strong>${CP.fmtPct(c.predicted_churn_probability, 1)}</strong> • Historical: ${CP.escapeHtml(c.historical_churn)}</span>
          </div>
          <span class="badge badge-muted">${CP.escapeHtml(exp.method)}</span>
        </div>
        <div class="grid-asymmetric" style="margin:0;gap:18px;">
          <div style="height:260px;position:relative;"><canvas id="expCustomerChart"></canvas></div>
          <div>
            <div class="field-label" style="color:var(--danger);margin-bottom:6px;">Increases Churn Probability</div>
            ${(exp.increasing_factors || []).map((f) => `<div class="factor-row"><div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">(${CP.escapeHtml(f.value)})</span></div><div class="factor-delta up">+${Number(f.contribution).toFixed(3)}</div></div>`).join("") || '<div class="form-hint">None</div>'}
            <div class="field-label" style="color:var(--success);margin:14px 0 6px;">Decreases Churn Probability</div>
            ${(exp.decreasing_factors || []).map((f) => `<div class="factor-row"><div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">(${CP.escapeHtml(f.value)})</span></div><div class="factor-delta down">${Number(f.contribution).toFixed(3)}</div></div>`).join("") || '<div class="form-hint">None</div>'}
          </div>
        </div>
      `;

      customerChart = CP.destroyChart(customerChart);
      customerChart = new Chart(document.getElementById("expCustomerChart"), {
        type: "bar",
        data: {
          labels: contribs.map((x) => `${x.label}: ${x.value}`),
          datasets: [{
            data: contribs.map((x) => x.contribution),
            backgroundColor: contribs.map((x) => x.contribution >= 0 ? CP.PALETTE.danger : CP.PALETTE.teal),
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
    } catch (err) {
      out.innerHTML = `<div class="callout callout-danger" style="margin:0;">${CP.escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("expCustomerSelect").addEventListener("change", (e) => {
    if (e.target.value) {
      document.getElementById("expCustomerInput").value = e.target.value;
      inspectCustomer(e.target.value);
    }
  });
  document.getElementById("expLookupBtn").addEventListener("click", () => {
    inspectCustomer(document.getElementById("expCustomerInput").value);
  });

  loadExplainability();
});
