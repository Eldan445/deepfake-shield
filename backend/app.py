"""
app.py — Backend REST API Server for "The Deepfake Shield"
==========================================================
Chapter 3 (Sections 3.3.2 & 3.3.4) System Architecture Implementation:
This Flask server acts as the backend inference engine in the client-server
architecture. It receives images, videos, and audio clips captured by the
Manifest V3 Chrome extension, routes them through fine-tuned Hugging Face
deepfake detection models and forensic analyzers, generates Explainable AI
(XAI) outputs, logs system performance telemetry for Chapter 4 evaluation,
and returns structured JSON verdicts to the browser.
"""

# ==============================================================================
# 1. STANDARD LIBRARY IMPORTS & PYTHON PATH CONFIGURATION
# ==============================================================================
import io
import mimetypes
import os
import sys
import time
import uuid

# Ensure the 'backend' directory is explicitly registered on Python's module
# search path so local package imports work regardless of working directory.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# ==============================================================================
# 2. THIRD-PARTY LIBRARY IMPORTS
# ==============================================================================
import requests
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

# ==============================================================================
# 3. INTERNAL APPLICATION MODULE IMPORTS
# ==============================================================================
from config import (
    AUDIO_MODEL_ID,
    DEVICE,
    IMAGE_MODEL_ID,
    MAX_CONTENT_LENGTH_MB,
    UPLOAD_DIR,
)
from detectors.audio_detector import audio_detector
from detectors.image_detector import image_detector
from detectors.video_detector import video_detector
from utils.telemetry import log_inference

# ==============================================================================
# 4. FLASK APPLICATION INITIALIZATION & MIDDLEWARE CONFIGURATION
# ==============================================================================
app = Flask(__name__)

# Cap maximum upload payload size (default: 50 MB) to protect system memory
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH_MB * 1024 * 1024

# Enable CORS so the Chrome extension popup and service worker can call localhost
CORS(app)


# ==============================================================================
# 5. MEDIA INGESTION HELPER
# ==============================================================================
def _fetch_media_bytes(req) -> tuple[bytes, str]:
    """
    Extracts raw media bytes and a resolved filename from an incoming request.

    Supports:
      1. Multipart File Upload (`multipart/form-data` with key `'file'`).
      2. Remote Media URL (`application/json` with key `'url'`), including
         browser-like User-Agent/Referer headers to bypass hotlink blocks and
         MIME-type extension inference for extensionless CDN URLs.

    Args:
        req: Active Flask `request` object.

    Returns:
        tuple[bytes, str]: Binary payload and filename with valid extension.
    """
    # Mode 1: Direct file upload from the extension popup or evaluation script
    if "file" in req.files:
        uploaded_file = req.files["file"]
        if not uploaded_file or uploaded_file.filename == "":
            raise ValueError("Uploaded file is empty or missing a filename.")
        return uploaded_file.read(), uploaded_file.filename

    # Mode 2: Remote URL captured from an in-page <img>, <video>, or <audio> tag
    payload = req.get_json(silent=True) or {}
    media_url = payload.get("url")
    if not media_url or not isinstance(media_url, str):
        raise ValueError("Request must include a multipart 'file' or a JSON 'url'.")

    try:
        # Include standard browser headers + Referer so CDNs do not return 403
        response = requests.get(
            media_url,
            timeout=15,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0"
                ),
                "Referer": media_url,
            },
        )
        response.raise_for_status()
    except requests.RequestException as net_err:
        raise ValueError(f"Failed to download remote media from URL: {net_err}") from net_err

    # Strip URL query parameters and infer extension from Content-Type if absent
    clean_path = media_url.split("?")[0]
    filename = clean_path.split("/")[-1] or "remote_media"
    if "." not in filename:
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        guessed_ext = mimetypes.guess_extension(content_type) or ".mp4"
        filename = f"{filename}{guessed_ext}"

    return response.content, filename


# ==============================================================================
# 6. SYSTEM HEALTH & MODEL METADATA ENDPOINTS (SECTION 3.3.4)
# ==============================================================================
@app.route("/api/status", methods=["GET"])
def api_status():
    """GET /api/status — Health check and model warm-state endpoint."""
    return jsonify({
        "status": "online",
        "service": "The Deepfake Shield API",
        "device": DEVICE,
        "loaded_models": {
            "image_and_video": image_detector.model is not None,
            "audio": audio_detector.model is not None,
        },
    }), 200


@app.route("/api/models", methods=["GET"])
def api_models():
    """GET /api/models — Lists active Hugging Face models and XAI methods."""
    return jsonify({
        "models": [
            {
                "modality": "image",
                "name": "DeepFake ViT + Error Level Analysis (ELA) Fusion",
                "huggingface_id": IMAGE_MODEL_ID,
                "explainability": "Input-Gradient Saliency Heatmap + JPEG ELA Residual Map",
            },
            {
                "modality": "video",
                "name": "DeepFake ViT Temporal Key-Frame Aggregator",
                "huggingface_id": IMAGE_MODEL_ID,
                "explainability": "Frame-by-Frame Probability Timeline + Peak Frame Heatmap",
            },
            {
                "modality": "audio",
                "name": "Wav2Vec2 Speech Anti-Spoofing Detector",
                "huggingface_id": AUDIO_MODEL_ID,
                "explainability": "1-Second Window Acoustic Anomaly Timeline",
            },
        ]
    }), 200


# ==============================================================================
# 7. MULTIMODAL DEEPFAKE DETECTION ENDPOINTS (SECTION 3.3.4)
# ==============================================================================
@app.route("/api/detect/image", methods=["POST"])
def detect_image():
    """POST /api/detect/image — Detects synthetic manipulation in images."""
    start_time = time.perf_counter()
    try:
        raw_bytes, _ = _fetch_media_bytes(request)
        pil_img = Image.open(io.BytesIO(raw_bytes))

        result = image_detector.predict(pil_img)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        result["latency_ms"] = round(latency_ms, 2)

        log_inference(
            endpoint="/api/detect/image",
            media_type="image",
            model_used=result["model_used"],
            verdict=result["verdict"],
            fake_prob=result["fake_probability"],
            latency_ms=latency_ms,
        )
        return jsonify(result), 200

    except UnidentifiedImageError:
        return jsonify({"error": "The provided file is not a valid or supported image."}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/detect/video", methods=["POST"])
def detect_video():
    """POST /api/detect/video — Detects facial deepfakes across sampled video frames."""
    start_time = time.perf_counter()
    temp_video_path = None

    try:
        raw_bytes, filename = _fetch_media_bytes(request)
        ext = os.path.splitext(filename)[1] or ".mp4"
        temp_video_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

        with open(temp_video_path, "wb") as tmp_file:
            tmp_file.write(raw_bytes)

        result = video_detector.predict(temp_video_path)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        result["latency_ms"] = round(latency_ms, 2)

        log_inference(
            endpoint="/api/detect/video",
            media_type="video",
            model_used=result["model_used"],
            verdict=result["verdict"],
            fake_prob=result["fake_probability"],
            latency_ms=latency_ms,
        )
        return jsonify(result), 200

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@app.route("/api/detect/audio", methods=["POST"])
def detect_audio():
    """POST /api/detect/audio — Detects AI-cloned or synthesized speech."""
    start_time = time.perf_counter()
    temp_audio_path = None

    try:
        raw_bytes, filename = _fetch_media_bytes(request)
        ext = os.path.splitext(filename)[1] or ".wav"
        temp_audio_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")

        with open(temp_audio_path, "wb") as tmp_file:
            tmp_file.write(raw_bytes)

        result = audio_detector.predict(temp_audio_path)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        result["latency_ms"] = round(latency_ms, 2)

        log_inference(
            endpoint="/api/detect/audio",
            media_type="audio",
            model_used=result["model_used"],
            verdict=result["verdict"],
            fake_prob=result["fake_probability"],
            latency_ms=latency_ms,
        )
        return jsonify(result), 200

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


# ==============================================================================
# 8. HTTP ERROR HANDLERS & ENTRY POINT
# ==============================================================================
@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify({
        "error": f"Uploaded media exceeds the {MAX_CONTENT_LENGTH_MB} MB size limit."
    }), 413


if __name__ == "__main__":
    print(f"[Deepfake Shield] Starting backend API on http://127.0.0.1:5000 (Device: {DEVICE})")
    app.run(host="127.0.0.1", port=5000, debug=False)