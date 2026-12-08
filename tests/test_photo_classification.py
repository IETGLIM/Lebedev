"""Unit tests for conservative archival-photo colour classification."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from photo_classification import classify_photo_color, is_monochrome_or_sepia


class PhotoClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        values = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
        self.gray = np.dstack((values, values, values))

        red = np.clip(values.astype(np.int16) + 26, 0, 255).astype(np.uint8)
        green = np.clip(values.astype(np.int16) + 13, 0, 255).astype(np.uint8)
        self.sepia = np.dstack((red, green, values))

        yy, xx = np.mgrid[:256, :256]
        self.color = np.zeros((256, 256, 3), dtype=np.uint8)
        self.color[:, :, 0] = (xx * 255 // 255).astype(np.uint8)
        self.color[:, :, 1] = (yy * 255 // 255).astype(np.uint8)
        self.color[:, :, 2] = ((xx + yy) * 255 // 510).astype(np.uint8)

    def test_neutral_grayscale(self) -> None:
        self.assertEqual(classify_photo_color(self.gray), "grayscale")
        self.assertTrue(is_monochrome_or_sepia(self.gray))

    def test_uniform_sepia_cast_is_not_mistaken_for_colour(self) -> None:
        self.assertEqual(classify_photo_color(self.sepia), "sepia")
        self.assertTrue(is_monochrome_or_sepia(self.sepia))

    def test_spatially_varying_colour_is_preserved(self) -> None:
        self.assertEqual(classify_photo_color(self.color), "color")
        self.assertFalse(is_monochrome_or_sepia(self.color))

    def test_invalid_input_is_safe(self) -> None:
        self.assertEqual(classify_photo_color(None), "unknown")
        self.assertEqual(classify_photo_color(np.zeros((10, 10, 2), dtype=np.uint8)), "unknown")


if __name__ == "__main__":
    unittest.main()
