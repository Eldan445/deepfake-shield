"""
video_detector.py — Video Deepfake Detection Module
===================================================
Chapter 3 (Sections 3.3.4 & 3.3.5) Implementation:
Extracts evenly spaced keyframes from uploaded or remote videos using OpenCV,
isolates the primary facial region when available, runs frame-level neural +
ELA deepfake classification, and aggregates temporal anomaly scores.
"""

import os
import cv2
import numpy as np
from PIL import Image

from config import VIDEO_MAX_FRAMES
from detectors.image_detector import image_detector
from explainability.explainer import generate_text_explanation


class VideoDeepfakeDetector:
    def __init__(self):
        self.face_cascade = None

        # Safely initialize OpenCV's Haar Cascade face detector if available
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            if os.path.exists(cascade_path):
                classifier = cv2.CascadeClassifier(cascade_path)
                if not classifier.empty():
                    self.face_cascade = classifier

    def _crop_primary_face(self, bgr_frame: np.ndarray) -> Image.Image:
        """
        Detects the largest frontal face in a video frame and returns a padded
        RGB crop. Falls back to the full RGB frame if no face is detected or if
        the cascade classifier is unavailable.
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        if self.face_cascade is not None:
            gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(64, 64)
            )
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                pad_x, pad_y = int(w * 0.2), int(h * 0.2)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(rgb.shape[1], x + w + pad_x)
                y2 = min(rgb.shape[0], y + h + pad_y)
                return Image.fromarray(rgb[y1:y2, x1:x2])

        return Image.fromarray(rgb)

    def predict(self, video_path: str) -> dict:
        """
        Samples up to VIDEO_MAX_FRAMES keyframes across the video duration,
        evaluates each frame, and returns an aggregated verdict with a
        frame-by-frame timeline and peak-frame XAI heatmaps.
        """
        if not hasattr(cv2, "VideoCapture"):
            raise RuntimeError(
                "OpenCV binary extensions are missing. Reinstall 'opencv-python-headless'."
            )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Unable to open video stream. Ensure FFmpeg/codecs are installed.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        sample_count = min(VIDEO_MAX_FRAMES, max(1, total_frames))
        indices = np.linspace(0, max(0, total_frames - 1), num=sample_count, dtype=int)

        frame_results = []
        peak_result = None
        peak_prob = -1.0

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue

            face_img = self._crop_primary_face(frame)
            res = image_detector.predict(face_img)
            prob = res["fake_probability"]
            timestamp_sec = round(float(idx) / fps, 2)

            frame_results.append({
                "frame_index": int(idx),
                "timestamp_sec": timestamp_sec,
                "fake_probability": prob,
                "verdict": res["verdict"],
            })

            if prob > peak_prob:
                peak_prob = prob
                peak_result = res

        cap.release()

        if not frame_results:
            raise ValueError("Unable to extract readable frames from the supplied video.")

        probs = [r["fake_probability"] for r in frame_results]
        # Weighted fusion of overall mean probability and top-3 peak suspicious frames
        top_k = sorted(probs, reverse=True)[: min(3, len(probs))]
        avg_fake_prob = float(0.6 * np.mean(probs) + 0.4 * np.mean(top_k))
        verdict = "FAKE" if avg_fake_prob >= 0.50 else "REAL"
        flagged_frames = sum(1 for p in probs if p >= 0.50)

        details = {
            "analyzed_frames": len(frame_results),
            "flagged_frames": flagged_frames,
            "frame_timeline": frame_results,
        }

        return {
            "verdict": verdict,
            "confidence": round(avg_fake_prob if verdict == "FAKE" else 1.0 - avg_fake_prob, 4),
            "fake_probability": round(avg_fake_prob, 4),
            "model_used": f"{image_detector.model_id} (Temporal Frame Fusion)",
            "details": details,
            "explanation": {
                "summary": generate_text_explanation("video", verdict, avg_fake_prob, details),
                "heatmap_base64": peak_result["explanation"]["heatmap_base64"] if peak_result else None,
                "ela_base64": peak_result["explanation"]["ela_base64"] if peak_result else None,
            },
        }


video_detector = VideoDeepfakeDetector()