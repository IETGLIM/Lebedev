"""Colour classification for scanned archival photographs.

Inspired by the luminance-binned residual-chroma analysis documented in
eman003/pixelift (MIT). This module is an independent OpenCV/NumPy implementation.
"""
from __future__ import annotations

import cv2
import numpy as np

LUMA = np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
ANALYSIS_SIDE = 768
MONO_THRESHOLD = 3.5


def _smooth(plane: np.ndarray, radius: int = 2) -> np.ndarray:
    """Small box filter used to suppress pixel-level scan/grain noise."""
    kernel = radius * 2 + 1
    return cv2.boxFilter(
        plane.astype(np.float32),
        ddepth=-1,
        ksize=(kernel, kernel),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )


def classify_photo_color(image_rgb: np.ndarray) -> str:
    """Return grayscale, sepia, faded_color, color or unknown.

    A single paper/chemical tint varies mainly with luminance. Real photograph
    colour leaves spatial chroma after predicting the expected tint at each
    luminance level. This avoids the RGB-difference failure on sepia prints.
    """
    if image_rgb is None or not isinstance(image_rgb, np.ndarray):
        return "unknown"
    if image_rgb.ndim == 2:
        return "grayscale"
    if image_rgb.ndim != 3 or image_rgb.shape[2] < 3 or image_rgb.size == 0:
        return "unknown"

    rgb = image_rgb[:, :, :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    height, width = rgb.shape[:2]
    scale = min(1.0, ANALYSIS_SIDE / float(max(height, width)))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    pixels = rgb.astype(np.float32)
    luma = pixels @ LUMA
    # Chroma residuals (blue-yellow and red-cyan directions).
    cb = _smooth(pixels[:, :, 2] - luma)
    cr = _smooth(pixels[:, :, 0] - luma)

    bins = np.clip((luma / 256.0 * 32.0).astype(np.int32), 0, 31).ravel()
    counts = np.bincount(bins, minlength=32).astype(np.float32)
    mean_cb = np.bincount(bins, weights=cb.ravel(), minlength=32) / np.maximum(counts, 1.0)
    mean_cr = np.bincount(bins, weights=cr.ravel(), minlength=32) / np.maximum(counts, 1.0)

    residual_cb = cb.ravel() - mean_cb[bins]
    residual_cr = cr.ravel() - mean_cr[bins]
    residual_chroma = np.hypot(residual_cb, residual_cr)

    # Ignore the most colourful 1% of pixels: stains, ink marks and scan fringes
    # should not turn an otherwise monochrome print into a colour photograph.
    keep_count = max(1, int(residual_chroma.size * 0.99))
    colorfulness = float(np.mean(np.partition(residual_chroma, keep_count - 1)[:keep_count]))
    tint_strength = float(np.mean(np.hypot(cb, cr)))

    if colorfulness < MONO_THRESHOLD:
        return "sepia" if tint_strength > 2.0 else "grayscale"

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    if float(np.median(saturation)) < 42.0 and float(np.percentile(saturation, 90)) < 115.0:
        return "faded_color"
    return "color"


def is_monochrome_or_sepia(image_rgb: np.ndarray) -> bool:
    """Whether the image should be offered to a monochrome colorizer."""
    return classify_photo_color(image_rgb) in {"grayscale", "sepia"}
