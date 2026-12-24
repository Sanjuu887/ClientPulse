/* Module 06 — Customer Segmentation (K-Means) */
document.addEventListener("DOMContentLoaded", () => {
  const CLUSTER_COLORS = ["#E36C73", "#16B8A6", "#D4AF70", "#5AA9E6", "#E6B65C", "#9B87F5"];
  let elbowChart = null;
  let silChart = null;
  let scatterChart = null;
  let churnChart = null;

  async function loadSegments() {
    try {
      const data = await CP.apiFetch("/api/segments/");
      document.getElementById("segK").textContent = `k = ${data.selected_k}`;
      document.getElementById("segSil").textContent = Number(data.selected_silhouette).toFixed(4);
      document.getElementById("segCount").textContent = CP.fmtNum(data.total_clustered_customers);
      document.getElementById("segDropped").textContent = `${data.dropped_missing_rows} dropped (blank TotalCharges)`;

      renderDiagnostics(data.evaluations || [], data.selected_k);
      renderScatter(data.profiles || [], data.scatter_points || []);
      renderSegmentChurn(data.profiles || []);
      renderProfileCardsAndTable(data.profiles || []);
    } catch (err) {
      CP.toast(`Failed to load segments: ${err.message}`, "error");
    }
  }

  function renderDiagnostics(evals, selectedK) {
    const P = CP.PALETTE;
    const labels = evals.map((e) => `k=${e.k}`);

    elbowChart = CP.destroyChart(elbowChart);
    elbowChart = new Chart(document.getElementById("chartElbow"), {
      type: "line",
      data: {
        labels,
        datasets: [{
          label: "Inertia (WCSS)",
          data: evals.map((e) => e.inertia),
          borderColor: P.teal,
          backgroundColor: P.tealSoft,
          fill: true,
          tension: 0.25,
          pointRadius: evals.map((e) => (e.k === selectedK ? 7 : 4)),
          pointBackgroundColor: evals.map((e) => (e.k === selectedK ? P.gold : P.teal)),
        }],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });

    silChart = CP.destroyChart(silChart);
    silChart = new Chart(document.getElementById("chartSilhouette"), {
      type: "bar",
      data: {
        labels,
        datasets: [{
          label: "Silhouette Score",
          data: evals.map((e) => e.silhouette),
          backgroundColor: evals.map((e) => (e.k === selectedK ? P.gold : "rgba(22, 184, 166, 0.55)")),
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });
  }

  function renderScatter(profiles, points) {
    const datasets = profiles.map((p, i) => ({
      label: `C${p.cluster_id}: ${p.label}`,
      data: points
        .filter((pt) => pt.cluster_id === p.cluster_id)
        .map((pt) => ({ x: pt.tenure, y: pt.monthly_charges, id: pt.customer_id, churn: pt.churn })),
      backgroundColor: CLUSTER_COLORS[i % CLUSTER_COLORS.length] + "AA",
      pointRadius: 3.5,
    }));

    scatterChart = CP.destroyChart(scatterChart);
    scatterChart = new Chart(document.getElementById("chartClusterScatter"), {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: "Tenure (months)" }, min: 0, max: 75 },
          y: { title: { display: true, text: "Monthly Charges ($)" }, min: 15, max: 125 },
        },
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const r = ctx.raw;
                return `${r.id}: ${r.x} mo, $${r.y}/mo (Hist. Churn: ${r.churn})`;
              },
            },
          },
        },
      },
    });
  }

  function renderSegmentChurn(profiles) {
    churnChart = CP.destroyChart(churnChart);
    churnChart = new Chart(document.getElementById("chartSegmentChurn"), {
      type: "bar",
      data: {
        labels: profiles.map((p) => `C${p.cluster_id}: ${p.label}`),
        datasets: [
          {
            label: "Historical Churn Rate %",
            data: profiles.map((p) => p.historical_churn_rate_pct),
            backgroundColor: profiles.map((_, i) => CLUSTER_COLORS[i % CLUSTER_COLORS.length]),
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { min: 0, max: 60, ticks: { callback: (v) => `${v}%` } } },
      },
    });
  }

  function renderProfileCardsAndTable(profiles) {
    const cardsEl = document.getElementById("segmentCardsGrid");
    cardsEl.innerHTML = profiles.map((p, i) => {
      const color = CLUSTER_COLORS[i % CLUSTER_COLORS.length];
      return `
        <div class="panel panel-pad" style="border-top:3px solid ${color};">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:8px;">
            <div>
              <span class="badge badge-muted">Cluster ${p.cluster_id}</span>
              <h4 style="margin:6px 0 0;font-size:15px;color:var(--text-primary);">${CP.escapeHtml(p.label)}</h4>
            </div>
            <div style="text-align:right;">
              <div style="font-size:22px;font-weight:700;color:${color};">${CP.fmtPct(p.historical_churn_rate_pct, 1)}</div>
              <div class="form-hint">Hist. Churn Rate</div>
            </div>
          </div>
          <p class="form-hint" style="font-size:12.5px;margin:0 0 12px;">${CP.escapeHtml(p.description)}</p>
          <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;">
            <div class="kv-item"><div class="kv-key">Customers</div><div class="kv-val">${CP.fmtNum(p.size)} (${p.share_pct}%)</div></div>
            <div class="kv-item"><div class="kv-key">Avg Tenure</div><div class="kv-val">${p.avg_tenure} mo</div></div>
            <div class="kv-item"><div class="kv-key">Avg Monthly</div><div class="kv-val">${CP.fmtCurrency(p.avg_monthly_charges, 2)}</div></div>
          </div>
        </div>
      `;
    }).join("");

    document.getElementById("segmentTableTbody").innerHTML = profiles.map((p) => `
      <tr>
        <td style="color:var(--text-primary);font-weight:600;">Cluster ${p.cluster_id} — ${CP.escapeHtml(p.label)}</td>
        <td class="num">${CP.fmtNum(p.size)}</td>
        <td class="num">${CP.fmtPct(p.share_pct, 1)}</td>
        <td class="num">${p.avg_tenure} mo</td>
        <td class="num">${CP.fmtCurrency(p.avg_monthly_charges, 2)}</td>
        <td class="num">${CP.fmtCurrency(p.avg_total_charges, 0)}</td>
        <td class="num" style="font-weight:700;color:${p.historical_churn_rate_pct >= 30 ? "var(--danger)" : "var(--success)"}">${CP.fmtPct(p.historical_churn_rate_pct, 1)}</td>
      </tr>
    `).join("");
  }

  loadSegments();
});
