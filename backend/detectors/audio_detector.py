"""
audio_detector.py — Deepfake Audio & Voice Cloning Detection Module
===================================================================
Chapter 3 (Sections 3.3.4 & 3.3.5) Implementation:
Resamples uploaded or remote audio streams to 16 kHz mono via Librosa/FFmpeg,
partitions speech into 1-second analysis windows, and runs a fine-tuned
Wav2Vec2 transformer model from Hugging Face to detect neural vocoder and
voice-cloning artifacts.
"""

# ==============================================================================
# 1. IMPORTS & DEPENDENCIES
# ==============================================================================
import threading

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from config import AUDIO_MODEL_ID, AUDIO_SAMPLE_RATE, DEVICE
from explainability.explainer import generate_text_explanation


# ==============================================================================
# 2. AUDIO DEEPFAKE DETECTOR CLASS
# ==============================================================================
class AudioDeepfakeDetector:
    """
    Lazy-loaded, thread-safe Wav2Vec2 audio anti-spoofing detector.
    """

    def __init__(self) -> None:
        self.model_id = AUDIO_MODEL_ID
        self.extractor = None
        self.model = None
        self.fake_idx = 1  # Default class index for spoofed/synthetic speech

        # Mutual-exclusion lock prevents duplicate model downloads when multiple
        # audio requests arrive concurrently before weights are cached in RAM.
        self._lock = threading.Lock()

    def _load(self) -> None:
        """
        Loads the Wav2Vec2 feature extractor and classification model into RAM
        using double-checked locking.
        """
        if self.model is not None:
            return

        with self._lock:
            if self.model is not None:
                return

            self.extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
            self.model = AutoModelForAudioClassification.from_pretrained(
                self.model_id
            ).to(DEVICE)
            self.model.eval()

            # Resolve the synthetic/spoof class index from the checkpoint config
            for idx, label in self.model.config.id2label.items():
                if any(
                    tag in label.lower()
                    for tag in ("fake", "spoof", "synthetic", "ai")
                ):
                    self.fake_idx = int(idx)
                    break

    def predict(self, audio_path: str) -> dict:
        """
        Evaluates an audio file across sequential 1-second windows (up to 10s)
        and returns an aggregated authenticity verdict and segment timeline.

        Args:
            audio_path (str): Filesystem path to the temporary audio file.

        Returns:
            dict: Structured verdict, confidence score, per-second anomaly
                  timeline, and plain-English acoustic explanation.
        """
        self._load()

        # Decode and resample audio to 16 kHz mono as expected by Wav2Vec2
        waveform, _ = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE, mono=True)
        if len(waveform) == 0:
            raise ValueError("Audio file contains no readable acoustic samples.")

        # Slice waveform into non-overlapping 1-second windows (max 10 windows)
        # to guarantee bounded, real-time latency on CPU hardware.
        win_len = AUDIO_SAMPLE_RATE
        step = AUDIO_SAMPLE_RATE
        windows = []

        for start in range(0, len(waveform), step):
            chunk = waveform[start : start + win_len]
            # Ignore trailing fragments shorter than 0.25s unless it's the only chunk
            if len(chunk) < win_len // 4 and len(windows) > 0:
                break
            # Zero-pad short chunks to a full 1-second frame
            if len(chunk) < win_len:
                chunk = np.pad(chunk, (0, win_len - len(chunk)))

            windows.append((round(start / AUDIO_SAMPLE_RATE, 2), chunk))
            if len(windows) >= 10:
                break

        segment_scores = []
        with torch.no_grad():
            for sec, chunk in windows:
                inputs = self.extractor(
                    chunk,
                    sampling_rate=AUDIO_SAMPLE_RATE,
                    return_tensors="pt",
                    padding=True,
                ).to(DEVICE)
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                fake_prob = float(probs[self.fake_idx].item())

                segment_scores.append({
                    "start_sec": sec,
                    "fake_probability": round(fake_prob, 4),
                })

        # Aggregate segment probabilities across the analyzed clip
        scores = [s["fake_probability"] for s in segment_scores]
        avg_fake_prob = float(np.mean(scores))
        verdict = "FAKE" if avg_fake_prob >= 0.50 else "REAL"
        flagged_windows = sum(1 for s in scores if s >= 0.50)

        details = {
            "total_windows": len(segment_scores),
            "flagged_windows": flagged_windows,
            "segment_timeline": segment_scores,
        }

        return {
            "verdict": verdict,
            "confidence": round(
                avg_fake_prob if verdict == "FAKE" else 1.0 - avg_fake_prob, 4
            ),
            "fake_probability": round(avg_fake_prob, 4),
            "model_used": self.model_id,
            "details": details,
            "explanation": {
                "summary": generate_text_explanation(
                    "audio", verdict, avg_fake_prob, details
                ),
                "heatmap_base64": None,
                "ela_base64": None,
            },
        }


# Singleton instance imported by Flask /api/detect/audio
audio_detector = AudioDeepfakeDetector()