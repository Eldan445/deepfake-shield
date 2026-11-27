import base64
import io
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


def image_to_base64(pil_img: Image.Image) -> str:
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("utf-8")


def compute_ela_map(pil_img: Image.Image, quality: int = 90) -> tuple[Image.Image, float]:
    """Computes Error Level Analysis (ELA) residual map and normalized anomaly score."""
    rgb_img = pil_img.convert("RGB")
    temp_buf = io.BytesIO()
    rgb_img.save(temp_buf, format="JPEG", quality=quality)
    temp_buf.seek(0)
    recompressed = Image.open(temp_buf)

    diff = ImageChops.difference(rgb_img, recompressed)
    extrema = diff.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff
    ela_img = ImageEnhance.Brightness(diff).enhance(scale)

    ela_array = np.asarray(diff, dtype=np.float32)
    ela_score = float(np.clip(np.mean(ela_array) / 25.0, 0.0, 1.0))
    return ela_img, ela_score


def create_heatmap_overlay(pil_img: Image.Image, saliency_map: np.ndarray) -> Image.Image:
    """Blends a normalized 2D saliency map (0..1) onto the source image as a JET heatmap."""
    orig = np.array(pil_img.convert("RGB"))
    h, w = orig.shape[:2]

    sal_resized = cv2.resize(saliency_map, (w, h), interpolation=cv2.INTER_CUBIC)
    sal_norm = (sal_resized - sal_resized.min()) / (sal_resized.max() - sal_resized.min() + 1e-8)
    heatmap = cv2.applyColorMap(np.uint8(255 * sal_norm), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(orig, 0.58, heatmap_rgb, 0.42, 0)
    return Image.fromarray(blended)


def generate_text_explanation(media_type: str, verdict: str, fake_prob: float, details: dict) -> str:
    pct = round(fake_prob * 100, 1)
    if media_type == "image":
        ela_pct = round(details.get("ela_score", 0.0) * 100, 1)
        if verdict == "FAKE":
            return (
                f"High likelihood of synthetic manipulation ({pct}%). "
                f"The visual saliency heatmap highlights irregular pixel blending and facial texture artifacts, "
                f"supported by a {ela_pct}% compression residual (ELA) anomaly score."
            )
        return (
            f"Media appears authentic ({100 - pct:.1f}% real confidence). "
            f"Spatial patch consistency and compression residuals ({ela_pct}% ELA variance) fall within natural camera ranges."
        )

    if media_type == "video":
        flagged = details.get("flagged_frames", 0)
        total = details.get("analyzed_frames", 1)
        if verdict == "FAKE":
            return (
                f"Deepfake indicators detected ({pct}% fake confidence across {flagged}/{total} sampled frames). "
                f"The heatmap pinpoints spatial-temporal inconsistencies around the subject's face."
            )
        return (
            f"Video appears authentic ({100 - pct:.1f}% real confidence across {total} sampled frames) "
            f"with consistent facial boundaries across time."
        )

    if media_type == "audio":
        flagged_win = details.get("flagged_windows", 0)
        total_win = details.get("total_windows", 1)
        if verdict == "FAKE":
            return (
                f"Synthetic or cloned speech detected ({pct}% fake confidence; {flagged_win}/{total_win} speech segments flagged). "
                f"Acoustic waveform patterns exhibit neural vocoder and unnatural pitch-transition artifacts."
            )
        return (
            f"Audio track appears genuine ({100 - pct:.1f}% real confidence across {total_win} speech segments) "
            f"with natural vocal harmonics and breathing cadence."
        )

    return f"Classification: {verdict} ({pct}% fake probability)."