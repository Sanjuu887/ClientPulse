/* ============================================================================
   ClientPulse Shared Frontend Utilities
   ============================================================================ */

window.CP = (function () {
  const PALETTE = {
    teal: "#16B8A6",
    tealSoft: "rgba(22, 184, 166, 0.25)",
    gold: "#D4AF70",
    goldSoft: "rgba(212, 175, 112, 0.25)",
    danger: "#E36C73",
    dangerSoft: "rgba(227, 108, 115, 0.28)",
    warning: "#E6B65C",
    success: "#42B883",
    successSoft: "rgba(66, 184, 131, 0.28)",
    info: "#5AA9E6",
    muted: "#91A0AE",
    grid: "rgba(145, 160, 174, 0.12)",
    text: "#E8EDF2",
    surface: "#172631",
  };

  function getCookie(name) {
    const parts = (`; ${document.cookie}`).split(`; ${name}=`);
    if (parts.length === 2) return decodeURIComponent(parts.pop().split(";").shift());
    return "";
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function apiFetch(url, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    const method = (options.method || "GET").toUpperCase();
    if (method !== "GET" && method !== "HEAD") {
      const csrf = getCookie("csrftoken");
      if (csrf && !headers["X-CSRFToken"]) {
        headers["X-CSRFToken"] = csrf;
      }
      if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
        headers["Content-Type"] = "application/json";
      }
    }

    const res = await fetch(url, Object.assign({}, options, { headers }));
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }

    if (!res.ok) {
      const msg = (data && (data.error || data.detail)) || `Request failed (${res.status})`;
      const err = new Error(msg);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function toast(message, type = "info", timeoutMs = 2600) {
    let container = document.getElementById("toastContainer");
    if (!container) {
      container = document.createElement("div");
      container.id = "toastContainer";
      container.className = "toast-container";
      document.body.appendChild(container);
    }
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 180ms ease";
      setTimeout(() => el.remove(), 200);
    }, timeoutMs);
  }

  function fmtNum(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toLocaleString("en-US");
  }

  function fmtCurrency(v, digits = 0) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return "$" + Number(v).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtPct(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Number(v).toFixed(digits)}%`;
  }

  function riskBadge(risk) {
    const r = String(risk || "").toLowerCase();
    if (r === "high") return `<span class="badge badge-high">High Risk</span>`;
    if (r === "medium") return `<span class="badge badge-medium">Medium Risk</span>`;
    if (r === "low") return `<span class="badge badge-low">Low Risk</span>`;
    return `<span class="badge badge-muted">${escapeHtml(risk || "—")}</span>`;
  }

  function priorityBadge(p) {
    const s = String(p || "").toLowerCase();
    if (s === "critical") return `<span class="badge badge-critical">Critical</span>`;
    if (s === "high") return `<span class="badge badge-high">High</span>`;
    if (s === "medium") return `<span class="badge badge-medium">Medium</span>`;
    return `<span class="badge badge-muted">${escapeHtml(p || "Standard")}</span>`;
  }

  function churnBadge(val, isHistorical = false) {
    const yes = String(val).toLowerCase() === "yes" || val === true;
    if (yes) {
      return isHistorical
        ? `<span class="badge badge-danger">Churned</span>`
        : `<span class="badge badge-danger">Yes</span>`;
    }
    return isHistorical
      ? `<span class="badge badge-success">Retained</span>`
      : `<span class="badge badge-success">No</span>`;
  }

  function debounce(fn, delay = 280) {
    let t;
    return function (...args) {
      clearTimeout(t);
      t = setTimeout(() => fn.apply(this, args), delay);
    };
  }

  function initChartDefaults() {
    if (!window.Chart) return;
    Chart.defaults.color = PALETTE.muted;
    Chart.defaults.font.family = '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    Chart.defaults.font.size = 11.5;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
    Chart.defaults.plugins.legend.labels.padding = 14;
    Chart.defaults.plugins.tooltip.backgroundColor = "#0c131a";
    Chart.defaults.plugins.tooltip.borderColor = "rgba(145, 160, 174, 0.28)";
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.titleColor = PALETTE.text;
    Chart.defaults.plugins.tooltip.bodyColor = "#b9c5d1";
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.cornerRadius = 8;
    Chart.defaults.scale.grid.color = PALETTE.grid;
    Chart.defaults.scale.border.color = "rgba(145, 160, 174, 0.14)";
  }

  function destroyChart(chartRef) {
    if (chartRef && typeof chartRef.destroy === "function") {
      chartRef.destroy();
    }
    return null;
  }

  function showChartEmpty(canvasId, message = "No data available for this selection.") {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.parentElement) return;
    canvas.style.display = "none";
    let empty = canvas.parentElement.querySelector(".chart-empty-state");
    if (!empty) {
      empty = document.createElement("div");
      empty.className = "empty-state chart-empty-state";
      canvas.parentElement.appendChild(empty);
    }
    empty.textContent = message;
  }

  function resetChartCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.parentElement) return null;
    const empty = canvas.parentElement.querySelector(".chart-empty-state");
    if (empty) empty.remove();
    canvas.style.display = "block";
    return canvas;
  }

  function openDrawer(title, bodyHtml) {
    const drawer = document.getElementById("globalDrawer");
    const backdrop = document.getElementById("drawerBackdrop");
    if (!drawer || !backdrop) return;
    document.getElementById("drawerTitle").textContent = title;
    document.getElementById("drawerBody").innerHTML = bodyHtml;
    drawer.classList.add("open");
    backdrop.classList.add("open");
  }

  function closeDrawer() {
    const drawer = document.getElementById("globalDrawer");
    const backdrop = document.getElementById("drawerBackdrop");
    if (drawer) drawer.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");
  }

  function openModal(title, bodyHtml) {
    const modal = document.getElementById("globalModal");
    if (!modal) return;
    document.getElementById("modalTitle").textContent = title;
    document.getElementById("modalBody").innerHTML = bodyHtml;
    modal.classList.add("open");
  }

  function closeModal() {
    const modal = document.getElementById("globalModal");
    if (modal) modal.classList.remove("open");
  }

  function downloadCsv(filename, rows) {
    const csv = rows
      .map((row) =>
        row.map((val) => {
          const s = val === null || val === undefined ? "" : String(val);
          return `"${s.replace(/"/g, '""')}"`;
        }).join(",")
      )
      .join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function bindSidebarToggle() {
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const btn = document.getElementById("menuToggle");
    if (btn && sidebar && backdrop) {
      btn.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        backdrop.classList.toggle("open");
      });
      backdrop.addEventListener("click", () => {
        sidebar.classList.remove("open");
        backdrop.classList.remove("open");
      });
    }
    const drawerClose = document.getElementById("drawerClose");
    const drawerBackdrop = document.getElementById("drawerBackdrop");
    if (drawerClose) drawerClose.addEventListener("click", closeDrawer);
    if (drawerBackdrop) drawerBackdrop.addEventListener("click", closeDrawer);

    const modalClose = document.getElementById("modalClose");
    const modal = document.getElementById("globalModal");
    if (modalClose) modalClose.addEventListener("click", closeModal);
    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal();
      });
    }
  }

  function renderPagination(containerEl, page, totalPages, onPage) {
    if (!containerEl) return;
    containerEl.innerHTML = "";
    const prev = document.createElement("button");
    prev.className = "btn btn-ghost btn-sm";
    prev.textContent = "Prev";
    prev.disabled = page <= 1;
    prev.addEventListener("click", () => onPage(page - 1));

    const label = document.createElement("span");
    label.style.padding = "0 6px";
    label.textContent = `Page ${page} of ${totalPages}`;

    const next = document.createElement("button");
    next.className = "btn btn-ghost btn-sm";
    next.textContent = "Next";
    next.disabled = page >= totalPages;
    next.addEventListener("click", () => onPage(page + 1));

    containerEl.appendChild(prev);
    containerEl.appendChild(label);
    containerEl.appendChild(next);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initChartDefaults();
    bindSidebarToggle();
  });

  return {
    PALETTE,
    apiFetch,
    escapeHtml,
    toast,
    fmtNum,
    fmtCurrency,
    fmtPct,
    riskBadge,
    priorityBadge,
    churnBadge,
    debounce,
    destroyChart,
    showChartEmpty,
    resetChartCanvas,
    openDrawer,
    closeDrawer,
    openModal,
    closeModal,
    downloadCsv,
    renderPagination,
  };
})();
