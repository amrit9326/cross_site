"""Synthetic image generators with KNOWN properties for feature tests."""
from __future__ import annotations

import numpy as np


def blank(h=128, w=128) -> np.ndarray:
    return np.full((h, w), 255, np.uint8)


def vertical_strokes(h=128, w=128, spacing=12, width=2, slant=0.0) -> np.ndarray:
    img = np.full((h, w), 255, np.uint8)
    for x0 in range(10, w - 10, spacing):
        for y in range(10, h - 10):
            x = int(x0 + slant * (y - h / 2))
            for dx in range(-width, width + 1):
                if 0 <= x + dx < w:
                    img[y, x + dx] = 0
    return img


def circles(h=128, w=128, r=8, n=5) -> np.ndarray:
    import cv2
    img = np.full((h, w), 255, np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(n):
        c = (int(rng.integers(r + 2, w - r - 2)), int(rng.integers(r + 2, h - r - 2)))
        cv2.circle(img, c, r, 0, 2)
    return img


def noise(h=128, w=128, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w)).astype(np.uint8)
