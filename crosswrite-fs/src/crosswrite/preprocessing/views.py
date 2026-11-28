"""Two-view preprocessing (spec Stage 4).

  * geometry-preserving view: mild illumination correction, border removal,
    conservative deskew, foreground mask. For layout / line geometry / slant.
  * style-normalized view: foreground crop, scale normalisation, binarisation,
    skeleton. For local shape / topology / texture.

Any data-dependent normalisation is fit on TRAIN only (handled upstream); the
per-image ops here are deterministic and self-contained, so they are safe to
cache before the split (spec: "purely deterministic image decoding may be
cached before the split").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Views:
    geometry: np.ndarray          # grayscale, deskewed, border-trimmed
    gmask: np.ndarray             # foreground mask of geometry view (bool)
    style: np.ndarray             # cropped, scale-normalised grayscale
    binary: np.ndarray            # binarised style view (ink=True)
    skeleton: np.ndarray          # 1-pixel skeleton (bool)
    quality: dict = field(default_factory=dict)
    valid: bool = True
    warnings: list = field(default_factory=list)


def _deskew(gray: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Conservative deskew using image moments of the ink mask."""
    inv = 255 - gray
    thr = inv > max(10, inv.mean())
    ys, xs = np.nonzero(thr)
    if len(xs) < 50:
        return gray
    coords = np.column_stack([xs, ys]).astype(np.float32)
    mean = coords.mean(0)
    cov = np.cov((coords - mean).T)
    if not np.all(np.isfinite(cov)):
        return gray
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, np.argmax(evals)]
    angle = np.degrees(np.arctan2(major[1], major[0]))
    # normalise toward horizontal text lines
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    angle = float(np.clip(angle, -max_angle, max_angle))
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _trim_border(gray: np.ndarray, pad: int = 4) -> np.ndarray:
    inv = 255 - gray
    thr = inv > max(10, inv.mean())
    ys, xs = np.nonzero(thr)
    if len(xs) == 0:
        return gray
    y0, y1 = max(0, ys.min() - pad), min(gray.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(gray.shape[1], xs.max() + pad)
    return gray[y0:y1, x0:x1]


def preprocess(image_path: str, target_h: int = 256) -> Views:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    warnings: list[str] = []
    if gray is None:
        return Views(*([np.zeros((1, 1))] * 5), valid=False, warnings=["unreadable"])

    # illumination correction (divide by blurred background)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
    corrected = cv2.divide(gray, bg, scale=255).astype(np.uint8)

    # geometry view
    geom = _deskew(corrected)
    geom = _trim_border(geom)
    inv = 255 - geom
    gmask = inv > max(10, inv.mean())
    fg = float(gmask.mean())
    if fg < 0.001:
        return Views(geom, gmask, geom, gmask, gmask, {"fg": fg}, valid=False,
                     warnings=["no_foreground"])

    # style view: crop to ink, scale so height == target_h
    style = _trim_border(geom)
    h, w = style.shape
    if h > 0:
        scale = target_h / h
        style = cv2.resize(style, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_AREA)

    # binarise (Otsu) + skeleton
    _, binv = cv2.threshold(255 - style, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = binv > 0
    skeleton = _skeletonize(binary)

    quality = {
        "fg_frac": fg,
        "height": int(gray.shape[0]),
        "width": int(gray.shape[1]),
        "style_shape": list(style.shape),
    }
    return Views(geometry=geom, gmask=gmask, style=style, binary=binary,
                 skeleton=skeleton, quality=quality, valid=True, warnings=warnings)


def _skeletonize(binary: np.ndarray) -> np.ndarray:
    try:
        from skimage.morphology import skeletonize
        return skeletonize(binary)
    except Exception:
        # morphological thinning fallback
        img = (binary * 255).astype(np.uint8)
        skel = np.zeros_like(img)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while True:
            opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, element)
            temp = cv2.subtract(img, opened)
            eroded = cv2.erode(img, element)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded
            if cv2.countNonZero(img) == 0:
                break
        return skel > 0
