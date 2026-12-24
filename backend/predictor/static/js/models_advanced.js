/* Model Performance Lab — Probability Calibration, Lift/Gains & ROI Simulator */
document.addEventListener("DOMContentLoaded", () => {
  const P = CP.PALETTE;
  let relChart = null;
  let probDistChart = null;
  let cumGainsChart = null;
  let liftChart = null;
  let roiProfitChart = null;
  let roiCostBenefitChart = null;
  let roiTargetedChart = null;
  let lastRoiData = null;

  // =========================================================================
  // 1. PROBABILITY CALIBRATION
  // =========================================================================
  async function loadCalibration() {
    try {
      const res = await CP.apiFetch("/api/models/calibration/");
      const methods = res.calibration.methods || {};
      const order = ["raw", "sigmoid", "isotonic"];
      const bestName = res.calibration.best_brier_method;

      document.getElementById("calibrationCards").innerHTML = order
        .filter((k) => methods[k])
        .map((k) => {
          const m = methods[k];
          const isBest = m.name === bestName;
          return `
            <div class="kpi-card" style="${isBest ? "border-color:rgba(22,184,166,0.45);" : ""}">
              <div class="kpi-header">
                <span class="kpi-label">${CP.escapeHtml(m.name)}</span>
                ${isBest ? `<span class="badge badge-teal">Lowest Brier</span>` : ""}
              </div>
              <div class="kpi-value ${isBest ? "accent" : ""}" style="font-size:23px;">${m.brier_score.toFixed(4)}</div>
              <div class="kpi-foot">Brier Score (lower is better)</div>
              <div class="kv-grid" style="margin-top:8px;gap:6px;">
                <div class="kv-item" style="padding:6px 8px;"><div class="kv-key">Log Loss</div><div class="kv-val mono">${m.log_loss.toFixed(4)}</div></div>
                <div class="kv-item" style="padding:6px 8px;"><div class="kv-key">Mean Pred / Act.</div><div class="kv-val mono">${(m.mean_predicted_prob * 100).toFixed(1)}% / ${(m.actual_churn_rate * 100).toFixed(1)}%</div></div>
              </div>
            </div>
          `;
        }).join("");

      const colors = { raw: P.teal, sigmoid: P.gold, isotonic: P.info };
      relChart = CP.destroyChart(relChart);
      relChart = new Chart(document.getElementById("chartReliability"), {
        type: "line",
        data: {
          datasets: [
            {
              label: "Perfectly Calibrated",
              data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
              borderColor: "rgba(145,160,174,0.45)",
              borderDash: [6, 5],
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false,
            },
            ...order.filter((k) => methods[k]).map((k) => ({
              label: `${methods[k].name} (Brier ${methods[k].brier_score.toFixed(4)})`,
              data: methods[k].reliability_bins.map((b) => ({
                x: b.mean_predicted,
                y: b.observed_rate,
                count: b.count,
                bin: b.bin_label,
              })),
              borderColor: colors[k],
              backgroundColor: colors[k],
              borderWidth: 2.2,
              pointRadius: 4,
              tension: 0.15,
              fill: false,
            })),
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "bottom" },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const r = ctx.raw;
                  if (!r.bin) return ctx.dataset.label;
                  return `${ctx.dataset.label} [${r.bin}, n=${r.count}]: Pred ${(r.x * 100).toFixed(1)}% vs Actual ${(r.y * 100).toFixed(1)}%`;
                },
              },
            },
          },
          scales: {
            x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Mean Predicted Probability" } },
            y: { type: "linear", min: 0, max: 1, title: { display: true, text: "Observed Churn Rate" } },
          },
        },
      });

      const binLabels = (methods.raw?.probability_distribution || []).map((b) => b.label);
      probDistChart = CP.destroyChart(probDistChart);
      probDistChart = new Chart(document.getElementById("chartProbDist"), {
        type: "bar",
        data: {
          labels: binLabels,
          datasets: order.filter((k) => methods[k]).map((k) => ({
            label: methods[k].name,
            data: methods[k].probability_distribution.map((b) => b.count),
            backgroundColor: colors[k] + "BB",
            borderRadius: 3,
          })),
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { title: { display: true, text: "Test Customers" } },
            x: { title: { display: true, text: "Predicted Probability Bin" } },
          },
        },
      });
    } catch (err) {
      document.getElementById("calibrationCards").innerHTML =
        `<div class="callout callout-danger" style="grid-column:1/-1;">Calibration data unavailable: ${CP.escapeHtml(err.message)}</div>`;
    }
  }

  // =========================================================================
  // 2. LIFT & CUMULATIVE GAINS
  // =========================================================================
  async function loadLiftGains() {
    try {
      const data = await CP.apiFetch("/api/models/lift/");
      const h = data.highlights || {};
      const t10 = h.top_10;
      const t20 = h.top_20;
      const t30 = h.top_30;

      document.getElementById("liftSubtitle").textContent =
        `Evaluated on ${CP.fmtNum(data.total_customers)} held-out test customers (${data.total_actual_churners} actual churners, ${data.baseline_churn_rate_pct}% baseline churn rate).`;

      document.getElementById("liftHighlights").innerHTML = [t10, t20, t30].filter(Boolean).map((row) => `
        <div class="kpi-card">
          <div class="kpi-label">Top ${row.top_pct}% Highest-Risk (${row.customers_targeted} customers)</div>
          <div class="kpi-value accent">${row.pct_all_churners_captured.toFixed(1)}%</div>
          <div class="kpi-foot">of all churners captured • Precision ${row.group_precision_pct.toFixed(1)}% • Lift <strong style="color:var(--accent-secondary)">${row.cumulative_lift.toFixed(2)}×</strong></div>
        </div>
      `).join("");

      if (t20) {
        document.getElementById("liftPlainSentence").innerHTML =
          `<strong>Plain-language takeaway:</strong> If the retention team contacts only the <strong>top 20%</strong> (${t20.customers_targeted} customers) ranked by predicted churn probability, the model identifies <strong>${t20.pct_all_churners_captured.toFixed(1)}%</strong> of all actual churners — <strong>${t20.cumulative_lift.toFixed(2)}×</strong> more effective than random targeting.`;
      }

      const gainsPts = data.cumulative_gains_curve || [];
      cumGainsChart = CP.destroyChart(cumGainsChart);
      cumGainsChart = new Chart(document.getElementById("chartCumGains"), {
        type: "line",
        data: {
          labels: gainsPts.map((p) => `${p.pct_targeted}%`),
          datasets: [
            {
              label: "Model Gains (% Churners Captured)",
              data: gainsPts.map((p) => p.pct_churners_captured),
              borderColor: P.teal,
              backgroundColor: P.tealSoft,
              borderWidth: 2.5,
              fill: true,
              tension: 0.2,
              pointRadius: 3.5,
            },
            {
              label: "Random Targeting",
              data: gainsPts.map((p) => p.random_pct),
              borderColor: "rgba(145,160,174,0.5)",
              borderDash: [5, 5],
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { min: 0, max: 100, ticks: { callback: (v) => `${v}%` }, title: { display: true, text: "% Churners Captured" } },
            x: { title: { display: true, text: "% of Customers Contacted" } },
          },
        },
      });

      const liftPts = data.lift_curve || [];
      liftChart = CP.destroyChart(liftChart);
      liftChart = new Chart(document.getElementById("chartLift"), {
        type: "line",
        data: {
          labels: liftPts.map((p) => `Top ${p.pct_targeted}%`),
          datasets: [
            {
              label: "Cumulative Lift",
              data: liftPts.map((p) => p.cumulative_lift),
              borderColor: P.gold,
              backgroundColor: P.gold,
              borderWidth: 2.5,
              tension: 0.2,
              pointRadius: 4,
              fill: false,
            },
            {
              label: "Decile Lift",
              data: liftPts.map((p) => p.decile_lift),
              type: "bar",
              backgroundColor: "rgba(22, 184, 166, 0.42)",
              borderRadius: 4,
            },
            {
              label: "Random (1.0×)",
              data: liftPts.map(() => 1.0),
              borderColor: "rgba(145,160,174,0.5)",
              borderDash: [5, 5],
              borderWidth: 1.4,
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { beginAtZero: true, title: { display: true, text: "Lift Multiplier (×)" } },
          },
        },
      });

      document.getElementById("liftDecileTbody").innerHTML = (data.deciles || []).map((r) => `
        <tr style="${[10, 20, 30].includes(r.top_pct) ? "background:rgba(22,184,166,0.06);" : ""}">
          <td style="font-weight:600;color:var(--text-primary);">Top ${r.top_pct}%</td>
          <td class="num mono">${r.customers_targeted}</td>
          <td class="num mono">${r.min_prob_pct.toFixed(1)}%–${r.max_prob_pct.toFixed(1)}%</td>
          <td class="num mono">${r.churners_in_bucket}</td>
          <td class="num mono">${r.cumulative_churners}</td>
          <td class="num mono" style="color:var(--accent-primary);font-weight:600;">${r.pct_all_churners_captured.toFixed(1)}%</td>
          <td class="num mono">${r.group_precision_pct.toFixed(1)}%</td>
          <td class="num mono" style="color:var(--accent-secondary);font-weight:600;">${r.cumulative_lift.toFixed(2)}×</td>
        </tr>
      `).join("");
    } catch (err) {
      document.getElementById("liftPlainSentence").textContent = `Lift data unavailable: ${err.message}`;
    }
  }

  // =========================================================================
  // 3. BUSINESS IMPACT & ROI SIMULATOR
  // =========================================================================
  function getRoiParams() {
    return {
      offer_cost: document.getElementById("roiOfferCost").value,
      contact_cost: document.getElementById("roiContactCost").value,
      success_rate_pct: document.getElementById("roiSuccessRate").value,
      remaining_tenure: document.getElementById("roiRemainingTenure").value,
      monthly_charges_override: document.getElementById("roiMonthlyOverride").value,
      budget: document.getElementById("roiBudget").value,
    };
  }

  function renderRoiInspect(tVal) {
    if (!lastRoiData || !lastRoiData.curve.length) return;
    document.getElementById("roiInspectVal").textContent = Number(tVal).toFixed(2);
    const point = lastRoiData.curve.reduce((best, cur) =>
      Math.abs(cur.threshold - tVal) < Math.abs(best.threshold - tVal) ? cur : best,
      lastRoiData.curve[0]
    );
    document.getElementById("roiInspectMetrics").innerHTML = `
      <div class="kv-grid" style="gap:8px;">
        <div class="kv-item"><div class="kv-key">Targeted Customers</div><div class="kv-val mono">${CP.fmtNum(point.targeted)}${point.budget_capped ? " (budget cap)" : ""}</div></div>
        <div class="kv-item"><div class="kv-key">Expected Saved</div><div class="kv-val mono" style="color:var(--success)">${point.expected_saved.toFixed(1)}</div></div>
        <div class="kv-item"><div class="kv-key">TP / FP / FN</div><div class="kv-val mono">${point.tp} / ${point.fp} / ${point.fn}</div></div>
        <div class="kv-item"><div class="kv-key">Prec. / Rec. / F1</div><div class="kv-val mono">${(point.precision * 100).toFixed(1)}% / ${(point.recall * 100).toFixed(1)}% / ${(point.f1 * 100).toFixed(1)}%</div></div>
        <div class="kv-item"><div class="kv-key">Est. Campaign Cost</div><div class="kv-val mono" style="color:var(--danger)">${CP.fmtCurrency(point.campaign_cost)}</div></div>
        <div class="kv-item"><div class="kv-key">Est. Retained Value</div><div class="kv-val mono" style="color:var(--accent-primary)">${CP.fmtCurrency(point.retained_value)}</div></div>
        <div class="kv-item"><div class="kv-key">Est. Net Profit</div><div class="kv-val mono" style="color:${point.net_profit >= 0 ? "var(--success)" : "var(--danger)"}">${CP.fmtCurrency(point.net_profit)}</div></div>
        <div class="kv-item"><div class="kv-key">Est. ROI %</div><div class="kv-val mono" style="color:var(--accent-secondary)">${point.roi_pct.toFixed(1)}%</div></div>
      </div>
    `;
  }

  async function runRoi() {
    try {
      const data = await CP.apiFetch("/api/models/roi/", {
        method: "POST",
        body: JSON.stringify(getRoiParams()),
      });
      lastRoiData = data;

      const curr = data.current_operating;
      const opt = data.optimal_business;
      const recThr = data.recommended_threshold;
      const oofCurve = data.oof_curve || [];
      const testCurve = data.curve || [];

      document.getElementById("roiCurrThr").textContent = Number(curr.threshold).toFixed(2);
      document.getElementById("roiCurrProfit").textContent = `Test Est. Profit: ${CP.fmtCurrency(curr.net_profit)} (${curr.targeted} targeted)`;
      document.getElementById("roiOptThr").textContent = Number(recThr).toFixed(2);
      document.getElementById("roiOptProfit").textContent = `Test Est. Profit: ${CP.fmtCurrency(opt.net_profit)} (OOF Est.: ${CP.fmtCurrency(data.oof_optimal.net_profit)})`;

      const diffEl = document.getElementById("roiProfitDiff");
      const sign = data.profit_difference >= 0 ? "+" : "-";
      diffEl.textContent = `${sign}${CP.fmtCurrency(Math.abs(data.profit_difference))}`;
      diffEl.style.color = data.profit_difference >= 0 ? "var(--success)" : "var(--danger)";
      document.getElementById("roiRecommendedNote").textContent =
        recThr === curr.threshold
          ? "OOF-selected cutoff matches existing 0.32 threshold"
          : `Break-even precision ≈ ${data.breakeven_precision_pct}% • X_test delta vs 0.32`;

      document.getElementById("roiOptSaved").textContent = `${opt.expected_saved.toFixed(1)} saved`;
      document.getElementById("roiOptCostFoot").textContent =
        `Test Cost ${CP.fmtCurrency(opt.campaign_cost)} • Value ${CP.fmtCurrency(opt.retained_value)}`;

      const profitSub = document.getElementById("roiProfitSub");
      if (profitSub) {
        profitSub.textContent = `Selection curve on 5-fold OOF validation (X_train, ${CP.fmtNum(data.selection_cohort_size)} rows) — break-even precision ≈ ${data.breakeven_precision_pct}%.`;
      }

      // Chart 1: OOF Profit vs Threshold (strictly the SELECTION curve, zero test leakage!)
      const oofLabels = oofCurve.map((c) => c.threshold.toFixed(2));
      roiProfitChart = CP.destroyChart(roiProfitChart);
      roiProfitChart = new Chart(document.getElementById("chartRoiProfit"), {
        type: "line",
        data: {
          labels: oofLabels,
          datasets: [{
            label: "OOF Validation Est. Net Profit ($)",
            data: oofCurve.map((c) => c.net_profit),
            borderColor: P.teal,
            backgroundColor: P.tealSoft,
            borderWidth: 2.3,
            fill: true,
            pointRadius: oofCurve.map((c) =>
              Math.abs(c.threshold - curr.threshold) < 0.005 || Math.abs(c.threshold - recThr) < 0.005 ? 6 : 0
            ),
            pointBackgroundColor: oofCurve.map((c) =>
              Math.abs(c.threshold - recThr) < 0.005 ? P.gold : P.danger
            ),
            tension: 0.2,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { ticks: { callback: (v) => `$${(v / 1000).toFixed(0)}k` } },
            x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Classification Threshold (Gold = OOF-Selected, Red = 0.32)" } },
          },
        },
      });

      const curve = testCurve;
      const labels = curve.map((c) => c.threshold.toFixed(2));

      // Chart 2: Cost vs Expected Benefit
      roiCostBenefitChart = CP.destroyChart(roiCostBenefitChart);
      roiCostBenefitChart = new Chart(document.getElementById("chartRoiCostBenefit"), {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Est. Retained Value ($)", data: curve.map((c) => c.retained_value), borderColor: P.success, borderWidth: 2.2, pointRadius: 0, tension: 0.2 },
            { label: "Est. Campaign Cost ($)", data: curve.map((c) => c.campaign_cost), borderColor: P.danger, borderWidth: 2.2, pointRadius: 0, tension: 0.2 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: {
            y: { ticks: { callback: (v) => `$${(v / 1000).toFixed(0)}k` } },
            x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Classification Threshold" } },
          },
        },
      });

      // Chart 3: Targeted vs Expected Saved
      roiTargetedChart = CP.destroyChart(roiTargetedChart);
      roiTargetedChart = new Chart(document.getElementById("chartRoiTargeted"), {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Targeted Customers", data: curve.map((c) => c.targeted), borderColor: P.info, borderWidth: 2, pointRadius: 0, tension: 0.2 },
            { label: "Expected Saved Customers", data: curve.map((c) => c.expected_saved), borderColor: P.gold, borderWidth: 2.3, pointRadius: 0, tension: 0.2 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: { x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Classification Threshold" } } },
        },
      });

      const slider = document.getElementById("roiInspectSlider");
      renderRoiInspect(parseFloat(slider.value));
    } catch (err) {
      CP.toast(`ROI simulation error: ${err.message}`, "error");
    }
  }

  const debouncedRoi = CP.debounce(runRoi, 280);
  ["roiOfferCost", "roiContactCost", "roiSuccessRate", "roiRemainingTenure", "roiMonthlyOverride", "roiBudget"].forEach((id) => {
    document.getElementById(id).addEventListener("input", debouncedRoi);
  });

  document.getElementById("roiResetBtn").addEventListener("click", () => {
    document.getElementById("roiOfferCost").value = 25;
    document.getElementById("roiContactCost").value = 5;
    document.getElementById("roiSuccessRate").value = 25;
    document.getElementById("roiRemainingTenure").value = 12;
    document.getElementById("roiMonthlyOverride").value = "";
    document.getElementById("roiBudget").value = "";
    document.getElementById("roiInspectSlider").value = "0.32";
    runRoi();
  });

  document.getElementById("roiInspectSlider").addEventListener("input", (e) => {
    renderRoiInspect(parseFloat(e.target.value));
  });
  document.getElementById("roiJumpOptBtn").addEventListener("click", () => {
    if (!lastRoiData) return;
    const opt = lastRoiData.optimal_business.threshold.toFixed(2);
    document.getElementById("roiInspectSlider").value = opt;
    renderRoiInspect(parseFloat(opt));
  });

  loadCalibration();
  loadLiftGains();
  runRoi();
});
