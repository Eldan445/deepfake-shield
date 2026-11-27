"""
image_detector.py — Hybrid Neural + Forensic Image Deepfake Detector
====================================================================
Chapter 3 (Sections 3.3.2 & 3.3.5) Implementation:
Combines a pre-trained Vision Transformer (ViT) deepfake classifier from
Hugging Face with Error Level Analysis (ELA) JPEG compression residuals and
input-gradient saliency maps to produce both high-accuracy verdicts and
human-understandable visual explanations.
"""

# ==============================================================================
# 1. IMPORTS & DEPENDENCIES
# ==============================================================================
import threading

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from config import DEVICE, IMAGE_MODEL_ID
from explainability.explainer import (
    compute_ela_map,
    create_heatmap_overlay,
    generate_text_explanation,
    image_to_base64,
)


# ==============================================================================
# 2. IMAGE DEEPFAKE DETECTOR CLASS
# ==============================================================================
class ImageDeepfakeDetector:
    """
    Lazy-loaded, thread-safe image deepfake classifier combining deep neural
    representations with Error Level Analysis (ELA).
    """

    def __init__(self) -> None:
        self.model_id = IMAGE_MODEL_ID
        self.processor = None
        self.model = None
        self.fake_idx = 1  # Default class index for synthetic/fake label

        # Mutual-exclusion lock prevents concurrent incoming HTTP requests from
        # triggering duplicate Hugging Face weight downloads on cold start.
        self._lock = threading.Lock()

    def _load(self) -> None:
        """
        Downloads (on first run) and loads the Vision Transformer processor and
        model weights into memory using double-checked locking.
        """
        # Fast path: return immediately if weights are already warm in RAM
        if self.model is not None:
            return

        with self._lock:
            # Re-verify inside the lock in case another thread finished loading
            if self.model is not None:
                return

            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageClassification.from_pretrained(
                self.model_id
            ).to(DEVICE)
            self.model.eval()

            # Dynamically resolve which output logit corresponds to "FAKE"
            # so label ordering differences across checkpoints never invert verdicts.
            for idx, label in self.model.config.id2label.items():
                if any(
                    tag in label.lower()
                    for tag in ("fake", "deepfake", "ai", "synthetic")
                ):
                    self.fake_idx = int(idx)
                    break

    def predict(self, pil_img: Image.Image) -> dict:
        """
        Runs hybrid neural + ELA inference and generates visual XAI maps.

        Args:
            pil_img (PIL.Image.Image): Input image decoded from upload or URL.

        Returns:
            dict: Structured verdict, confidence score, raw probabilities,
                  plain-English summary, and base64-encoded XAI heatmaps.
        """
        self._load()

        # Normalize input image to 3-channel RGB (strips alpha channels if PNG)
        rgb_img = pil_img.convert("RGB")

        # Preprocess image tensor and enable gradient tracking on input pixels
        # so we can compute a pixel-level saliency map after the forward pass.
        inputs = self.processor(images=rgb_img, return_tensors="pt").to(DEVICE)
        pixel_values = inputs["pixel_values"].clone().detach().requires_grad_(True)

        # Forward pass through the Vision Transformer
        outputs = self.model(pixel_values=pixel_values)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        neural_fake_prob = float(probs[self.fake_idx].item())

        # Backward pass wrt the "fake" class logit to extract spatial attribution
        self.model.zero_grad()
        outputs.logits[0, self.fake_idx].backward()
        grads = (
            pixel_values.grad.detach()
            .abs()
            .squeeze(0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        # Compute JPEG Error Level Analysis (ELA) compression residual map
        ela_img, ela_score = compute_ela_map(rgb_img)

        # Hybrid ensemble fusion: 85% Vision Transformer + 15% ELA residual score
        fused_fake_prob = float(
            np.clip(0.85 * neural_fake_prob + 0.15 * ela_score, 0.0, 1.0)
        )
        verdict = "FAKE" if fused_fake_prob >= 0.50 else "REAL"

        # Render blended JET heatmap overlay for the extension popup UI
        heatmap_overlay = create_heatmap_overlay(rgb_img, grads)

        details = {
            "neural_score": round(neural_fake_prob, 4),
            "ela_score": round(ela_score, 4),
        }

        return {
            "verdict": verdict,
            "confidence": round(
                fused_fake_prob if verdict == "FAKE" else 1.0 - fused_fake_prob, 4
            ),
            "fake_probability": round(fused_fake_prob, 4),
            "model_used": f"{self.model_id} + ELA",
            "details": details,
            "explanation": {
                "summary": generate_text_explanation(
                    "image", verdict, fused_fake_prob, details
                ),
                "heatmap_base64": image_to_base64(heatmap_overlay),
                "ela_base64": image_to_base64(ela_img),
            },
        }


# Singleton instance shared across /api/detect/image and /api/detect/video
image_detector = ImageDeepfakeDetector()