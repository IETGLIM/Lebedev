"""Conservative colour-type classification for scanned archival photographs.

Input must be an RGB uint8 NumPy array. The classifier deliberately treats a
uniform old-paper/sepia cast as monochrome so colourization backends can run.
"""
from __future__ import annotations

import cv2
import numpy as np


def classify_photo_color(image_rgb: np.ndarray) -> str:
    """Return grayscale, sepia, faded_color, color or unknown.

    The decision uses both global chroma and its spatial variation. A simple
    mean RGB-channel-difference test incorrectly labels uniformly toned sepia
    prints as colour photographs.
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

    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.float32)
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    sat_mean = float(np.mean(saturation))
    sat_p90 = float(np.percentile(saturation, 90))
    a_spread = float(np.std(a))
    b_spread = float(np.std(b))
    b_bias = float(np.median(b) - 128.0)

    # True neutral monochrome scans (allowing small codec/scan noise).
    if sat_mean < 8.0 and sat_p90 < 20.0:
        return "grayscale"

    # Sepia/chemical ageing is usually a nearly uniform warm chroma offset:
    # high average saturation can coexist with very low spatial a/b variation.
    if (
        a_spread < 7.0
        and b_spread < 10.0
        and abs(b_bias) >= 4.0
        and sat_mean >= 12.0
    ):
        return "sepia"

    # Low-saturation but spatially varying chroma is more likely faded colour
    # than a uniformly tinted monochrome print.
    if float(np.median(saturation)) < 42.0 and sat_p90 < 115.0:
        return "faded_color"
    return "color"


def is_monochrome_or_sepia(image_rgb: np.ndarray) -> bool:
    """Whether the image should be offered to a monochrome colorizer."""
    return classify_photo_color(image_rgb) in {"grayscale", "sepia"}
