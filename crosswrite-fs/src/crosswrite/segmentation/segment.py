"""Line / patch segmentation (spec Stage 4/5).

Graceful degradation: if line segmentation fails we return an empty list and
the caller keeps page-level features, marking line-dependent features missing
(never zero-filled).
"""
from __future__ import annotations

import numpy as np


def segment_lines(binary: np.ndarray, min_rows: int = 3) -> list[tuple[int, int]]:
    """Horizontal projection -> (y0, y1) line bands. Returns [] on failure."""
    if binary.size == 0 or binary.ndim != 2:
        return []
    row_ink = binary.sum(axis=1).astype(float)
    if row_ink.max() <= 0:
        return []
    thr = 0.1 * row_ink.max()
    active = row_ink > thr
    bands: list[tuple[int, int]] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            if i - start >= min_rows:
                bands.append((start, i))
            start = None
    if start is not None and len(active) - start >= min_rows:
        bands.append((start, len(active)))
    return bands


def extract_patches(binary: np.ndarray, patch: int = 48, stride: int = 48,
                    min_ink: float = 0.02, max_patches: int = 64) -> list[np.ndarray]:
    """Grid patches with enough ink. Deterministic order."""
    if binary.size == 0 or binary.ndim != 2:
        return []
    h, w = binary.shape
    out: list[np.ndarray] = []
    for y in range(0, max(1, h - patch + 1), stride):
        for x in range(0, max(1, w - patch + 1), stride):
            p = binary[y:y + patch, x:x + patch]
            if p.shape == (patch, patch) and p.mean() >= min_ink:
                out.append(p)
                if len(out) >= max_patches:
                    return out
    return out
