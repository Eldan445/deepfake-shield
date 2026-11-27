# 🛡️ The Deepfake Shield

**Real-Time Multimodal Deepfake Detection Browser Extension with Explainable AI (XAI)**

[![Manifest V3](https://img.shields.io/badge/Chrome%20Extension-Manifest%20V3-4285F4?logo=googlechrome&logoColor=white)](https://developer.chrome.com/docs/extensions/mv3/)
[![Backend](https://img.shields.io/badge/Backend-Python%20%7C%20Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Models](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**The Deepfake Shield** is a lightweight client-server cybersecurity prototype designed to bring real-time AI media verification directly into everyday web browsing. It detects synthetic manipulation across **images**, **videos**, and **audio** while providing human-readable explanations, **input-gradient saliency heatmaps**, and **Error Level Analysis (ELA)** maps.

---

## ✨ Key Features

- **In-Page Media Scanning:** Automatically detects `<img>`, `<video>`, and `<audio>` elements on webpages and injects an interactive **🛡️ Shield Scan** badge for one-click verification.
- **Direct File Verification Popup:** Upload local images (`.jpg`, `.png`, `.webp`), videos (`.mp4`, `.webm`), or voice recordings (`.wav`, `.mp3`, `.flac`) directly inside the extension popup.
- **Hybrid Neural + Forensic Pipeline:**
  - **Image Detection:** Fuses a fine-tuned Vision Transformer (`prithivMLmods/Deep-Fake-Detector-v2-Model`) with JPEG Error Level Analysis (ELA) compression residuals.
  - **Video Detection:** Extracts evenly spaced keyframes via OpenCV, isolates facial regions using Haar cascades, and aggregates temporal frame anomalies.
  - **Audio Detection:** Evaluates 16 kHz speech in 1-second windows using a fine-tuned Wav2Vec2 anti-spoofing transformer (`Bgeorge/deepfake-audio-detector-wav2vec2`).
- **Explainable AI (XAI) Visuals:** Generates side-by-side **Saliency Heatmaps** and **ELA Compression Maps** alongside plain-English forensic summaries so non-expert users understand *why* media was flagged.
- **Automated Telemetry Logging:** Captures inference latency (`ms`), CPU utilization, and RAM usage into `backend/logs/system_logs.csv` for empirical benchmarking.

---

## 🏗️ System Architecture

```text
┌────────────────────────────────────┐         HTTP / JSON         ┌─────────────────────────────────────────┐
│   Chrome Extension (Manifest V3)   │ ──────────────────────────► │         Flask REST API Server           │
│  • content.js (In-page Scan Badge) │                             │  • /api/detect/image  • /api/status     │
│  • background.js (Service Worker)  │ ◄────────────────────────── │  • /api/detect/video  • /api/models     │
│  • popup.html/js (XAI Dashboard)   │    Verdict + XAI Heatmaps   │  • /api/detect/audio  • Telemetry CSV   │
└────────────────────────────────────┘                             └────────────────────┬────────────────────┘
                                                                                        │
                                                                    ┌───────────────────┴───────────────────┐
                                                                    │  Hugging Face Models + OpenCV + ELA   │
                                                                    │  • ViT DeepFake Detector + ELA Fusion │
                                                                    │  • Wav2Vec2 Deepfake Speech Detector  │
                                                                    └───────────────────────────────────────┘