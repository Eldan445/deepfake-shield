function attachScanBadges() {
  const mediaElements = document.querySelectorAll("img, video, audio");

  mediaElements.forEach((el) => {
    if (el.dataset.dfsAttached) return;

    const src = el.currentSrc || el.src;
    if (!src || src.startsWith("data:") || src.startsWith("blob:")) return;

    // Skip tiny UI icons
    if (el.tagName === "IMG" && (el.width < 120 || el.height < 120)) return;

    el.dataset.dfsAttached = "true";
    const mediaType = el.tagName.toLowerCase() === "img" ? "image" : el.tagName.toLowerCase();

    const parent = el.parentElement;
    if (!parent) return;
    if (getComputedStyle(parent).position === "static") {
      parent.style.position = "relative";
    }

    const btn = document.createElement("button");
    btn.className = "dfs-scan-btn";
    btn.textContent = "🛡️ Shield Scan";

    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      btn.textContent = "⏳ Scanning...";
      btn.disabled = true;

      chrome.runtime.sendMessage(
        { type: "ANALYZE_URL", mediaType, url: src },
        (response) => {
          btn.disabled = false;
          if (!response || !response.ok) {
            btn.textContent = "⚠️ API Error";
            return;
          }
          const { verdict, confidence } = response.data;
          const pct = (confidence * 100).toFixed(1);
          btn.classList.remove("fake", "real");
          btn.classList.add(verdict.toLowerCase());
          btn.textContent = `${verdict === "FAKE" ? "🚨 FAKE" : "✅ REAL"} (${pct}%)`;
        }
      );
    });

    parent.appendChild(btn);
  });
}

attachScanBadges();
const observer = new MutationObserver(() => attachScanBadges());
observer.observe(document.body, { childList: true, subtree: true });