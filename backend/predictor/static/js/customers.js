/* Module 02 — Customer Explorer */
document.addEventListener("DOMContentLoaded", () => {
  const state = {
    page: 1,
    page_size: 20,
    sort_by: "risk_probability",
    sort_dir: "desc",
    search: "",
    contract: "all",
    payment_method: "all",
    tenure_band: "all",
    churn: "all",
    risk_category: "all",
    min_charges: "",
    max_charges: "",
  };
  let filtersReady = false;

  const tbody = document.getElementById("customersTbody");
  const selContract = document.getElementById("cContract");
  const selPayment = document.getElementById("cPayment");
  const selTenure = document.getElementById("cTenure");

  function fillSelect(el, list) {
    el.innerHTML = `<option value="all">All</option>` +
      list.map((v) => `<option value="${CP.escapeHtml(v)}">${CP.escapeHtml(v)}</option>`).join("");
  }

  async function loadCustomers() {
    const qs = new URLSearchParams();
    Object.entries(state).forEach(([k, v]) => {
      if (v !== "" && v !== null && v !== "all") qs.set(k, v);
    });
    try {
      const data = await CP.apiFetch(`/api/customers/?${qs.toString()}`);
      if (!filtersReady && data.filter_options) {
        fillSelect(selContract, data.filter_options.contracts);
        fillSelect(selPayment, data.filter_options.payment_methods);
        fillSelect(selTenure, data.filter_options.tenure_bands);
        filtersReady = true;
      }

      document.getElementById("cCountLabel").textContent =
        `${CP.fmtNum(data.total)} matching customer records (sorted by ${state.sort_by.replace("_", " ")} ${state.sort_dir})`;

      const start = data.total === 0 ? 0 : (data.page - 1) * data.page_size + 1;
      const end = Math.min(data.total, data.page * data.page_size);
      document.getElementById("cRangeLabel").textContent = `Showing ${CP.fmtNum(start)}–${CP.fmtNum(end)} of ${CP.fmtNum(data.total)}`;

      if (!data.results.length) {
        tbody.innerHTML = `<tr><td colspan="10" class="empty-state">No customers match your current filters.</td></tr>`;
      } else {
        tbody.innerHTML = data.results.map((r) => `
          <tr class="clickable" data-id="${CP.escapeHtml(r.customer_id)}">
            <td class="mono" style="color:var(--accent-primary);font-weight:600;">${CP.escapeHtml(r.customer_id)}</td>
            <td>${CP.escapeHtml(r.gender)}${r.senior_citizen === "Yes" ? " • Senior" : ""}<br><span class="form-hint">Partner: ${CP.escapeHtml(r.partner)} • Dep: ${CP.escapeHtml(r.dependents)}</span></td>
            <td class="num">${r.tenure} mo</td>
            <td>${CP.escapeHtml(r.internet_service)}<br><span class="form-hint">Phone: ${CP.escapeHtml(r.phone_service)}</span></td>
            <td>${CP.escapeHtml(r.contract)}</td>
            <td>${CP.escapeHtml(r.payment_method.replace(" (automatic)", " (auto)"))}</td>
            <td class="num">${CP.fmtCurrency(r.monthly_charges, 2)}</td>
            <td class="num">${r.total_charges !== null ? CP.fmtCurrency(r.total_charges, 2) : "—"}</td>
            <td>${CP.churnBadge(r.historical_churn, true)}</td>
            <td class="num">
              <div style="font-weight:600;color:var(--text-primary);">${r.predicted_churn_probability !== null ? CP.fmtPct(r.predicted_churn_probability, 1) : "—"}</div>
              <div style="margin-top:3px;">${CP.riskBadge(r.risk_category)}</div>
            </td>
          </tr>
        `).join("");

        tbody.querySelectorAll("tr.clickable").forEach((tr) => {
          tr.addEventListener("click", () => openProfile(tr.dataset.id));
        });
      }

      CP.renderPagination(
        document.getElementById("cPagination"),
        data.page,
        data.total_pages,
        (nextPage) => {
          state.page = nextPage;
          loadCustomers();
        }
      );
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="10" class="empty-state">Error loading customers: ${CP.escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function openProfile(customerId) {
    CP.openDrawer(`Customer ${customerId}`, `<div class="loading-state"><div class="spinner"></div>Loading profile &amp; local explanation…</div>`);
    try {
      const data = await CP.apiFetch(`/api/customers/${encodeURIComponent(customerId)}/`);
      const c = data.customer;
      const a = c.attributes || {};
      const exp = data.explanation || {};
      const ret = data.retention || {};

      const incHtml = (exp.increasing_factors || []).map((f) => `
        <div class="factor-row">
          <div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">(${CP.escapeHtml(f.value)})</span></div>
          <div class="factor-delta up">+${Number(f.contribution).toFixed(3)}</div>
        </div>
      `).join("") || `<div class="form-hint">None</div>`;

      const decHtml = (exp.decreasing_factors || []).map((f) => `
        <div class="factor-row">
          <div class="factor-name">${CP.escapeHtml(f.label)} <span class="factor-val">(${CP.escapeHtml(f.value)})</span></div>
          <div class="factor-delta down">${Number(f.contribution).toFixed(3)}</div>
        </div>
      `).join("") || `<div class="form-hint">None</div>`;

      const actionsHtml = (ret.suggested_actions || []).map((x) => `<li>${CP.escapeHtml(x)}</li>`).join("");

      const html = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px;">
          <div>
            <div class="form-hint">Model Predicted Risk (${CP.escapeHtml(data.model_name)})</div>
            <div style="font-size:28px;font-weight:700;color:var(--text-primary);">${CP.fmtPct(c.predicted_churn_probability, 1)}</div>
          </div>
          <div style="text-align:right;display:flex;flex-direction:column;gap:6px;align-items:flex-end;">
            ${CP.riskBadge(c.risk_category)}
            <span class="form-hint">Historical Status: ${CP.churnBadge(c.historical_churn, true)}</span>
          </div>
        </div>

        <div class="callout callout-gold" style="margin-bottom:16px;">
          Historical Churn (${CP.escapeHtml(c.historical_churn)}) is the actual past label in the dataset.
          Predicted Churn (${CP.escapeHtml(c.predicted_churn)}) is the live model estimate at threshold ${(data.threshold_used * 100).toFixed(0)}%.
        </div>

        <h4 class="panel-title" style="margin-bottom:10px;">Account &amp; Service Attributes</h4>
        <div class="kv-grid" style="margin-bottom:18px;">
          <div class="kv-item"><div class="kv-key">Tenure</div><div class="kv-val">${c.tenure} months</div></div>
          <div class="kv-item"><div class="kv-key">Segment (K-Means)</div><div class="kv-val">${CP.escapeHtml(c.cluster_label)}</div></div>
          <div class="kv-item"><div class="kv-key">Contract</div><div class="kv-val">${CP.escapeHtml(a.Contract)}</div></div>
          <div class="kv-item"><div class="kv-key">Payment Method</div><div class="kv-val">${CP.escapeHtml(a.PaymentMethod)}</div></div>
          <div class="kv-item"><div class="kv-key">Monthly Charges</div><div class="kv-val">${CP.fmtCurrency(a.MonthlyCharges, 2)}</div></div>
          <div class="kv-item"><div class="kv-key">Total Charges</div><div class="kv-val">${a.TotalCharges !== null ? CP.fmtCurrency(a.TotalCharges, 2) : "—"}</div></div>
          <div class="kv-item"><div class="kv-key">Internet Service</div><div class="kv-val">${CP.escapeHtml(a.InternetService)}</div></div>
          <div class="kv-item"><div class="kv-key">Tech Support</div><div class="kv-val">${CP.escapeHtml(a.TechSupport)}</div></div>
          <div class="kv-item"><div class="kv-key">Online Security</div><div class="kv-val">${CP.escapeHtml(a.OnlineSecurity)}</div></div>
          <div class="kv-item"><div class="kv-key">Paperless Billing</div><div class="kv-val">${CP.escapeHtml(a.PaperlessBilling)}</div></div>
        </div>

        <h4 class="panel-title" style="margin-bottom:6px;">Factors Increasing Churn Risk</h4>
        <div style="margin-bottom:14px;">${incHtml}</div>

        <h4 class="panel-title" style="margin-bottom:6px;">Factors Decreasing Churn Risk</h4>
        <div style="margin-bottom:18px;">${decHtml}</div>

        <h4 class="panel-title" style="margin-bottom:6px;">Suggested Retention Actions ${CP.priorityBadge(ret.priority)}</h4>
        <ul class="action-list">${actionsHtml}</ul>
        <p class="form-hint" style="margin-top:10px;">Method: ${CP.escapeHtml(exp.method || "—")}</p>
      `;
      CP.openDrawer(`Customer ${c.customer_id}`, html);
    } catch (err) {
      CP.openDrawer(`Customer ${customerId}`, `<div class="callout callout-danger">${CP.escapeHtml(err.message)}</div>`);
    }
  }

  // Filter bindings
  const searchEl = document.getElementById("cSearch");
  searchEl.addEventListener("input", CP.debounce(() => {
    state.search = searchEl.value.trim();
    state.page = 1;
    loadCustomers();
  }, 300));

  [
    ["cContract", "contract"],
    ["cPayment", "payment_method"],
    ["cTenure", "tenure_band"],
    ["cChurn", "churn"],
    ["cRisk", "risk_category"],
    ["cMinCharge", "min_charges"],
    ["cMaxCharge", "max_charges"],
  ].forEach(([id, key]) => {
    document.getElementById(id).addEventListener("change", (e) => {
      state[key] = e.target.value;
      state.page = 1;
      loadCustomers();
    });
  });

  document.querySelectorAll("th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.sort_by === col) {
        state.sort_dir = state.sort_dir === "asc" ? "desc" : "asc";
      } else {
        state.sort_by = col;
        state.sort_dir = "desc";
      }
      state.page = 1;
      loadCustomers();
    });
  });

  document.getElementById("cReset").addEventListener("click", () => {
    searchEl.value = "";
    ["cContract", "cPayment", "cTenure", "cChurn", "cRisk"].forEach((id) => {
      document.getElementById(id).value = "all";
    });
    document.getElementById("cMinCharge").value = "";
    document.getElementById("cMaxCharge").value = "";
    Object.assign(state, {
      page: 1, search: "", contract: "all", payment_method: "all",
      tenure_band: "all", churn: "all", risk_category: "all",
      min_charges: "", max_charges: "",
    });
    loadCustomers();
  });

  loadCustomers();
});
