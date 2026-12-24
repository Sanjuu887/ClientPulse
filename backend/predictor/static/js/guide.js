/* ClientPulse Documentation Workspace — Section-based navigation, search & rail */
document.addEventListener("DOMContentLoaded", () => {
  const navItems = Array.from(document.querySelectorAll(".doc-nav-item"));
  const navGroups = Array.from(document.querySelectorAll(".doc-nav-group"));
  const articles = Array.from(document.querySelectorAll(".doc-article"));
  const sectionIds = navItems.map((b) => b.dataset.section);

  const sidebar = document.getElementById("docSidebar");
  const backdrop = document.getElementById("docBackdrop");
  const menuBtn = document.getElementById("docMenuBtn");
  const searchInput = document.getElementById("docSearch");

  const prevBtn = document.getElementById("docPrevBtn");
  const nextBtn = document.getElementById("docNextBtn");
  const prevTitle = document.getElementById("docPrevTitle");
  const nextTitle = document.getElementById("docNextTitle");
  const railTocWrap = document.getElementById("railTocWrap");
  const railTocList = document.getElementById("railTocList");

  function closeMobileDrawer() {
    sidebar.classList.remove("open");
    backdrop.classList.remove("open");
  }

  function updateRailToc(articleEl) {
    const headings = Array.from(articleEl.querySelectorAll("h2, h3"));
    if (!headings.length) {
      railTocWrap.style.display = "none";
      railTocList.innerHTML = "";
      return;
    }
    railTocWrap.style.display = "block";
    railTocList.innerHTML = "";
    headings.forEach((h, idx) => {
      if (!h.id) h.id = `${articleEl.id}-h-${idx}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "doc-rail-link";
      btn.style.paddingLeft = h.tagName === "H3" ? "10px" : "0";
      btn.textContent = h.textContent;
      btn.addEventListener("click", () => h.scrollIntoView({ behavior: "smooth", block: "start" }));
      railTocList.appendChild(btn);
    });
  }

  function showSection(sectionKey, pushHash = true) {
    const idx = sectionIds.indexOf(sectionKey);
    const validKey = idx >= 0 ? sectionKey : "landing";
    const activeIdx = sectionIds.indexOf(validKey);

    navItems.forEach((b) => b.classList.toggle("active", b.dataset.section === validKey));
    let activeArticle = null;
    articles.forEach((a) => {
      const match = a.id === `sec-${validKey}`;
      a.classList.toggle("active", match);
      if (match) activeArticle = a;
    });

    if (activeArticle) updateRailToc(activeArticle);

    // Update Prev / Next pager
    if (activeIdx > 0) {
      const prevKey = sectionIds[activeIdx - 1];
      prevBtn.style.visibility = "visible";
      prevTitle.textContent = navItems[activeIdx - 1].textContent;
      prevBtn.onclick = () => showSection(prevKey);
    } else {
      prevBtn.style.visibility = "hidden";
    }

    if (activeIdx < sectionIds.length - 1) {
      const nextKey = sectionIds[activeIdx + 1];
      nextBtn.style.visibility = "visible";
      nextTitle.textContent = navItems[activeIdx + 1].textContent;
      nextBtn.onclick = () => showSection(nextKey);
    } else {
      nextBtn.style.visibility = "hidden";
    }

    if (pushHash) {
      const targetHash = validKey === "landing" ? "" : `#${validKey}`;
      if (window.location.hash !== targetHash) {
        history.replaceState(null, "", targetHash || window.location.pathname);
      }
    }

    window.scrollTo({ top: 0, behavior: "auto" });
    closeMobileDrawer();
  }

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => showSection(btn.dataset.section));
  });

  document.querySelectorAll("[data-goto]").forEach((el) => {
    el.addEventListener("click", () => showSection(el.dataset.goto));
  });

  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      showSection(el.dataset.nav);
    });
  });

  // Mobile drawer toggle
  if (menuBtn) {
    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("open");
    });
  }
  if (backdrop) backdrop.addEventListener("click", closeMobileDrawer);

  // Live sidebar + content search
  if (searchInput) {
    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      navGroups.forEach((grp) => {
        const btns = Array.from(grp.querySelectorAll(".doc-nav-item"));
        let anyVisible = false;
        btns.forEach((b) => {
          const sec = document.getElementById(`sec-${b.dataset.section}`);
          const textMatch = !q || b.textContent.toLowerCase().includes(q) || (sec && sec.textContent.toLowerCase().includes(q));
          b.style.display = textMatch ? "flex" : "none";
          if (textMatch) anyVisible = true;
        });
        grp.style.display = anyVisible ? "block" : "none";
      });
    });
  }

  // Deep-link via URL hash on initial load
  const initialHash = window.location.hash.replace("#", "").trim();
  showSection(initialHash || "landing", false);
});
