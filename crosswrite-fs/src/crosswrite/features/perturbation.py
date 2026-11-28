"""Real perturbation-robustness scoring for NIRFS component #5 (spec Stage 9).

For a set of TRAIN sample images, re-extract features under controlled
perturbations (blur, JPEG, downscale, contrast, small rotation, noise) and
measure each base feature's relative sensitivity. A low median relative change
=> robust => high robustness score in [0,1]. Computed train-only, cached.
"""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger
from ..preprocessing.views import preprocess
from .families import extract_all
from .registry import REGISTRY

log = get_logger()


def _perturb(gray: np.ndarray, kind: str) -> np.ndarray:
    import cv2
    if kind == "blur":
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    if kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 40])
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else gray
    if kind == "downscale":
        h, w = gray.shape
        small = cv2.resize(gray, (max(1, w // 2), max(1, h // 2)))
        return cv2.resize(small, (w, h))
    if kind == "contrast":
        return np.clip(((gray.astype(np.float32) - 128) * 0.8 + 128), 0, 255).astype(np.uint8)
    if kind == "rotate":
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)
        return cv2.warpAffine(gray, M, (w, h), borderValue=255)
    if kind == "noise":
        rng = np.random.default_rng(0)
        return np.clip(gray.astype(np.float32) + rng.normal(0, 8, gray.shape), 0, 255).astype(np.uint8)
    return gray


def _views_from_array(gray):
    import cv2
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, gray)
        return preprocess(f.name)


KINDS = ("blur", "jpeg", "downscale", "contrast", "rotate", "noise")


def perturbation_robustness_scores(image_paths: list[str], max_images: int = 40,
                                   seed: int = 0) -> dict[str, float]:
    """Return {base_feature_name: robustness in [0,1]} over sampled TRAIN images."""
    import cv2
    names = REGISTRY.names()
    rng = np.random.default_rng(seed)
    if len(image_paths) > max_images:
        image_paths = list(rng.choice(image_paths, max_images, replace=False))

    # collect relative changes per feature across images & perturbations
    rel_changes = {n: [] for n in names}
    for p in image_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        base = extract_all(_views_from_array(gray))
        for kind in KINDS:
            pert = extract_all(_views_from_array(_perturb(gray, kind)))
            for n in names:
                a, b = base.get(n, np.nan), pert.get(n, np.nan)
                if np.isfinite(a) and np.isfinite(b):
                    denom = abs(a) + abs(b) + 1e-6
                    rel_changes[n].append(abs(a - b) / denom)

    scores = {}
    for n in names:
        if rel_changes[n]:
            med = float(np.median(rel_changes[n]))
            scores[n] = float(np.clip(1.0 - med, 0.0, 1.0))
        else:
            scores[n] = 0.5
    log.info("Perturbation robustness computed over %d images x %d perturbations",
             len(image_paths), len(KINDS))
    return scores
