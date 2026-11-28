"""Probability calibration + threshold selection + abstention (spec Stage 10).

Calibrate on a WRITER-DISJOINT calibration partition (Platt / isotonic),
selected via training-only validation. Threshold frozen on validation before
test evaluation. Abstention rules derived from train/val quality, never test.
"""
from __future__ import annotations

import numpy as np

from ..evaluation.metrics import eer


class Calibrator:
    def __init__(self, method: str = "isotonic"):
        self.method = method
        self._model = None

    def fit(self, scores: np.ndarray, labels: np.ndarray):
        scores = np.asarray(scores, float)
        labels = np.asarray(labels, int)
        if self.method == "none" or labels.min() == labels.max():
            self._model = ("identity", None)
            return self
        if self.method == "platt":
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(max_iter=1000)
            lr.fit(scores.reshape(-1, 1), labels)
            self._model = ("platt", lr)
        else:  # isotonic
            from sklearn.isotonic import IsotonicRegression
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            ir.fit(scores, labels)
            self._model = ("isotonic", ir)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, float)
        kind, m = self._model
        if kind == "identity":
            return scores
        if kind == "platt":
            return m.predict_proba(scores.reshape(-1, 1))[:, 1]
        return m.transform(scores)


def pick_threshold(scores: np.ndarray, labels: np.ndarray, target_fmr: float | None = None) -> float:
    """If target_fmr given, threshold achieving that FMR on validation; else the
    EER threshold."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    order = np.argsort(-scores)
    s, y = scores[order], labels[order]
    N = max(1, int((y == 0).sum()))
    fp = np.cumsum(y == 0)
    fmr = fp / N
    if target_fmr is not None:
        ok = np.where(fmr <= target_fmr)[0]
        if len(ok):
            return float(s[ok[-1]])
    # EER threshold
    P = max(1, int((y == 1).sum()))
    tp = np.cumsum(y == 1)
    fnmr = 1 - tp / P
    i = int(np.argmin(np.abs(fmr - fnmr)))
    return float(s[i])
