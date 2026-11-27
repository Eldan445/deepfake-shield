const API_BASE = "http://127.0.0.1:5000";

document.addEventListener("DOMContentLoaded", () => {
  checkApiStatus();
  loadStoredState();

  document.getElementById("analyzeBtn").addEventListener("click", handleFileAnalyze);
});

function checkApiStatus() {
  const badge = document.getElementById("statusBadge");
  chrome.runtime.sendMessage({ type: "CHECK_STATUS" }, (res) => {
    if (res && res.ok) {
      badge.textContent = `Online (${res.data.device.toUpperCase()})`;
      badge.className = "badge online";
    } else {
      badge.textContent = "Backend Offline";
      badge.className = "badge offline";
    }
  });
}

async function handleFileAnalyze() {
  const modality = document.getElementById("modalitySelect").value;
  const fileInput = document.getElementById("mediaFileInput");
  const btn = document.getElementById("analyzeBtn");

  if (!fileInput.files.length) {
    alert("Select an image, video, or audio file first.");
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("file", file);

  btn.disabled = true;
  btn.textContent = "Running Forensic Inference...";

  try {
    const res = await fetch(`${API_BASE}/api/detect/${modality}`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed");

    const record = {
      timestamp: new Date().toLocaleTimeString(),
      mediaType: modality,
      source: file.name,
      ...data,
    };

    chrome.runtime.sendMessage({ type: "SAVE_HISTORY", item: record });
    renderResult(record);
    loadStoredState();
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Media";
  }
}

function renderResult(item) {
  const section = document.getElementById("resultSection");
  section.classList.remove("hidden");

  const pill = document.getElementById("verdictLabel");
  pill.textContent = item.verdict;
  pill.className = `verdict-pill ${item.verdict}`;

  document.getElementById("confidenceText").textContent =
    `Confidence: ${(item.confidence * 100).toFixed(1)}%`;
  document.getElementById("latencyText").textContent = `${item.latency_ms} ms`;
  document.getElementById("explanationText").textContent = item.explanation.summary;

  const visualBox = document.getElementById("visualExplainBox");
  if (item.explanation.heatmap_base64) {
    visualBox.classList.remove("hidden");
    document.getElementById("heatmapImg").src = item.explanation.heatmap_base64;
    document.getElementById("elaImg").src = item.explanation.ela_base64;
  } else {
    visualBox.classList.add("hidden");
  }
}

function loadStoredState() {
  chrome.storage.local.get({ history: [], latestResult: null }, (res) => {
    if (res.latestResult) {
      renderResult(res.latestResult);
    }
    const list = document.getElementById("historyList");
    list.innerHTML = "";
    res.history.forEach((h) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>[${h.mediaType.toUpperCase()}] ${h.source}</span><strong>${h.verdict} (${(h.confidence * 100).toFixed(0)}%)</strong>`;
      list.appendChild(li);
    });
  });
}