const API_BASE = "http://127.0.0.1:5000";

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "CHECK_STATUS") {
    fetch(`${API_BASE}/api/status`)
      .then((res) => res.json())
      .then((data) => sendResponse({ ok: true, data }))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (message.type === "ANALYZE_URL") {
    const endpoint = `${API_BASE}/api/detect/${message.mediaType}`;
    fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: message.url }),
    })
      .then(async (res) => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Detection failed");
        saveHistoryItem({
          timestamp: new Date().toLocaleTimeString(),
          mediaType: message.mediaType,
          source: message.url.slice(0, 60),
          ...data,
        });
        sendResponse({ ok: true, data });
      })
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (message.type === "SAVE_HISTORY") {
    saveHistoryItem(message.item);
    sendResponse({ ok: true });
  }
});

function saveHistoryItem(item) {
  chrome.storage.local.get({ history: [] }, (res) => {
    const updated = [item, ...res.history].slice(0, 15);
    chrome.storage.local.set({ history: updated, latestResult: item });
  });
}