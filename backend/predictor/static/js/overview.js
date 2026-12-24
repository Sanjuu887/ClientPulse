/* Module 01 — Customer Analytics Overview Dashboard */
document.addEventListener("DOMContentLoaded", () => {
  const charts = {};
  const filters = {
    contract: "all",
    internet_service: "all",
    payment_method: "all",
    tenure_band: "all",
  };
  let filtersPopulated = false;

  const selContract = document.getElementById("fContract");
  const selInternet = document.getElementById("fInternet");
  const selPayment = document.getElementById("fPayment");
  const selTenure = document.getElementById("fTenure");

  function populateSelect(el, values, defaultLabel) {
    const current = el.value;
    el.innerHTML = `<option value="all">${defaultLabel}</option>` +
      values.map((v) => `<option value="${CP.escapeHtml(v)}">${CP.escapeHtml(v)}</option>`).join("");
    if (values.includes(current)) el.value = current;
  }

  async function loadOverview() {
    const qs = new URLSearchParams();
    Object.entries(filters).forEach(([k, v]) => {
      if (v && v !== "all") qs.set(k, v);
    });
    try {
      const data = await CP.apiFetch(`/api/analytics/overview/?${qs.toString()}`);
      if (!filtersPopulated && data.filter_options) {
        populateSelect(selContract, data.filter_options.contracts, "All Contracts");
        populateSelect(selInternet, data.filter_options.internet_services, "All Services");
        populateSelect(selPayment, data.filter_options.payment_methods, "All Methods");
        populateSelect(selTenure, data.filter_options.tenure_bands, "All Tenures");
        filtersPopulated = true;
      }
      renderKpis(data.kpis);
      renderCharts(data.charts);
    } catch (err) {
      CP.toast(`Failed to load analytics: ${err.message}`, "error");
    }
  }

  function renderKpis(k) {
    document.getElementById("kpiTotal").textContent = CP.fmtNum(k.total_customers);
    document.getElementById("kpiAvgTenure").textContent = `Avg subscription length: ${k.avg_tenure_months} months`;
    document.getElementById("kpiChurnRate").textContent = CP.fmtPct(k.historical_churn_rate_pct);
    document.getElementById("kpiChurnedCount").textContent = `${CP.fmtNum(k.total_churned_historical)} customers who cancelled in the dataset`;
    document.getElementById("kpiRetentionRate").textContent = CP.fmtPct(k.historical_retention_rate_pct);
    document.getElementById("kpiRetainedCount").textContent = `${CP.fmtNum(k.total_retained_historical)} customers who stayed in the dataset`;
    document.getElementById("kpiHighRisk").textContent = CP.fmtNum(k.model_high_risk_customers);
    document.getElementById("kpiHighRiskShare").textContent = `${CP.fmtPct(k.high_risk_share_pct)} currently flagged high risk by model`;
    document.getElementById("kpiHighRiskCharges").textContent = CP.fmtCurrency(k.estimated_high_risk_monthly_charges);
    document.getElementById("kpiAvgCharges").textContent = CP.fmtCurrency(k.avg_monthly_charges, 2);
    document.getElementById("kpiTotalCharges").textContent = `Total monthly billing: ${CP.fmtCurrency(k.total_monthly_charges)}`;
    document.getElementById("kpiRiskSplit").innerHTML =
      `<span style="color:var(--success)">${CP.fmtNum(k.model_low_risk_customers)}</span> / ` +
      `<span style="color:var(--warning)">${CP.fmtNum(k.model_medium_risk_customers)}</span> / ` +
      `<span style="color:var(--danger)">${CP.fmtNum(k.model_high_risk_customers)}</span>`;
  }

  function renderCharts(c) {
    const P = CP.PALETTE;
    const hasRows = c.by_contract && c.by_contract.length > 0;
    const ids = [
      "chartContract", "chartChurnDist", "chartRiskDist", "chartTenureBand",
      "chartPayment", "chartInternet", "chartMonthlyHist", "chartTenureHist",
    ];
    if (!hasRows) {
      ids.forEach((id) => {
        charts[id] = CP.destroyChart(charts[id]);
        CP.showChartEmpty(id, "No customers match the selected filters.");
      });
      return;
    }
    ids.forEach((id) => CP.resetChartCanvas(id));

    // 1. Contract Stacked Bar + Churn Rate line (order: 0 draws line clearly above bars)
    charts.contract = CP.destroyChart(charts.contract);
    charts.contract = new Chart(document.getElementById("chartContract"), {
      type: "bar",
      data: {
        labels: c.by_contract.map((x) => x.label),
        datasets: [
          {
            label: "Retained (Hist.)",
            data: c.by_contract.map((x) => x.retained),
            backgroundColor: P.teal,
            borderRadius: 4,
            stack: "a",
            order: 2,
          },
          {
            label: "Churned (Hist.)",
            data: c.by_contract.map((x) => x.churned),
            backgroundColor: P.danger,
            borderRadius: 4,
            stack: "a",
            order: 2,
          },
          {
            label: "Churn Rate %",
            data: c.by_contract.map((x) => x.churn_rate_pct),
            type: "line",
            yAxisID: "y1",
            borderColor: P.gold,
            backgroundColor: P.gold,
            borderWidth: 2.5,
            tension: 0.25,
            pointRadius: 5,
            pointBackgroundColor: P.gold,
            order: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { stacked: true, title: { display: true, text: "Customers" } },
          y1: {
            position: "right",
            min: 0,
            max: 100,
            grid: { drawOnChartArea: false },
            ticks: { callback: (v) => `${v}%` },
          },
        },
      },
    });

    // 2. Historical Churn Doughnut
    charts.churnDist = CP.destroyChart(charts.churnDist);
    charts.churnDist = new Chart(document.getElementById("chartChurnDist"), {
      type: "doughnut",
      data: {
        labels: c.churn_distribution.map((x) => x.label.replace(" (Historical)", "")),
        datasets: [{
          data: c.churn_distribution.map((x) => x.count),
          backgroundColor: [P.success, P.danger],
          borderColor: P.surface,
          borderWidth: 2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "62%",
        plugins: {
          title: { display: true, text: "Historical Labels", color: P.text, font: { size: 12 } },
          legend: { position: "bottom" },
        },
      },
    });

    // 3. Model Risk Distribution Doughnut
    charts.riskDist = CP.destroyChart(charts.riskDist);
    charts.riskDist = new Chart(document.getElementById("chartRiskDist"), {
      type: "doughnut",
      data: {
        labels: c.risk_distribution.map((x) => x.label),
        datasets: [{
          data: c.risk_distribution.map((x) => x.count),
          backgroundColor: [P.teal, P.warning, P.danger],
          borderColor: P.surface,
          borderWidth: 2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "62%",
        plugins: {
          title: { display: true, text: "Model Risk Tiers", color: P.text, font: { size: 12 } },
          legend: { position: "bottom" },
        },
      },
    });

    // 4. Tenure Band Churn Rate
    charts.tenureBand = CP.destroyChart(charts.tenureBand);
    charts.tenureBand = new Chart(document.getElementById("chartTenureBand"), {
      type: "bar",
      data: {
        labels: c.by_tenure_band.map((x) => x.label),
        datasets: [{
          label: "Historical Churn Rate %",
          data: c.by_tenure_band.map((x) => x.churn_rate_pct),
          backgroundColor: [P.danger, P.warning, P.gold, P.teal],
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { min: 0, max: 60, ticks: { callback: (v) => `${v}%` } } },
      },
    });

    // 5. Payment Method Churn Rate (horizontal bar)
    charts.payment = CP.destroyChart(charts.payment);
    charts.payment = new Chart(document.getElementById("chartPayment"), {
      type: "bar",
      data: {
        labels: c.by_payment_method.map((x) => x.label.replace(" (automatic)", " (auto)")),
        datasets: [{
          label: "Churn Rate %",
          data: c.by_payment_method.map((x) => x.churn_rate_pct),
          backgroundColor: P.teal,
          borderRadius: 5,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { x: { min: 0, max: 60, ticks: { callback: (v) => `${v}%` } } },
      },
    });

    // 6. Internet Service
    charts.internet = CP.destroyChart(charts.internet);
    charts.internet = new Chart(document.getElementById("chartInternet"), {
      type: "bar",
      data: {
        labels: c.by_internet_service.map((x) => x.label),
        datasets: [{
          label: "Churn Rate %",
          data: c.by_internet_service.map((x) => x.churn_rate_pct),
          backgroundColor: [P.danger, P.teal, P.muted],
          borderRadius: 5,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { min: 0, max: 60, ticks: { callback: (v) => `${v}%` } } },
      },
    });

    // 7. Monthly Charges Distribution
    charts.monthlyHist = CP.destroyChart(charts.monthlyHist);
    charts.monthlyHist = new Chart(document.getElementById("chartMonthlyHist"), {
      type: "bar",
      data: {
        labels: c.monthly_charges_distribution.map((x) => x.label),
        datasets: [
          { label: "Retained", data: c.monthly_charges_distribution.map((x) => x.retained), backgroundColor: P.teal, stack: "m" },
          { label: "Churned", data: c.monthly_charges_distribution.map((x) => x.churned), backgroundColor: P.danger, stack: "m" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { stacked: true } },
      },
    });

    // 8. Tenure Distribution
    charts.tenureHist = CP.destroyChart(charts.tenureHist);
    charts.tenureHist = new Chart(document.getElementById("chartTenureHist"), {
      type: "bar",
      data: {
        labels: c.tenure_distribution.map((x) => x.label),
        datasets: [
          { label: "Retained", data: c.tenure_distribution.map((x) => x.retained), backgroundColor: P.teal, stack: "t" },
          { label: "Churned", data: c.tenure_distribution.map((x) => x.churned), backgroundColor: P.danger, stack: "t" },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { stacked: true } },
      },
    });
  }

  [
    [selContract, "contract"],
    [selInternet, "internet_service"],
    [selPayment, "payment_method"],
    [selTenure, "tenure_band"],
  ].forEach(([el, key]) => {
    el.addEventListener("change", () => {
      filters[key] = el.value;
      loadOverview();
    });
  });

  document.getElementById("resetOverviewFilters").addEventListener("click", () => {
    Object.keys(filters).forEach((k) => { filters[k] = "all"; });
    selContract.value = "all";
    selInternet.value = "all";
    selPayment.value = "all";
    selTenure.value = "all";
    loadOverview();
  });

  loadOverview();
});
