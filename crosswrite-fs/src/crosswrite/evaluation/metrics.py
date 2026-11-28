"""Biometric metrics (spec section 7): EER, FNMR@FMR, ROC-AUC, worst-domain,
macro-mean. Scores are same-writer probabilities (higher = more likely same).
"""
from __future__ import annotations

import numpy as np

# sentinel for operating points that cannot be estimated
NOT_ESTIMABLE = float("nan")
MIN_IMPOSTORS_FOR = {0.01: 200, 0.001: 10000}


def _roc(labels: np.ndarray, scores: np.ndarray):
    """Return (fmr, tpr, thresholds) sorted by threshold descending.
    labels: 1=genuine, 0=impostor. scores: higher=more 'same'."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)
    s = scores[order]
    y = labels[order]
    P = max(1, int((y == 1).sum()))
    N = max(1, int((y == 0).sum()))
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = tp / P                 # = 1 - FNMR
    fmr = fp / N                 # false match rate
    return fmr, tpr, s


def eer(labels, scores) -> float:
    """Equal error rate via linear interpolation of FNMR and FMR."""
    fmr, tpr, _ = _roc(labels, scores)
    fnmr = 1.0 - tpr
    diff = fmr - fnmr
    # find sign change
    idx = np.where(np.diff(np.sign(diff)))[0]
    if len(idx) == 0:
        return float(np.mean([fmr[-1], fnmr[0]]))
    i = idx[0]
    # interpolate between i and i+1
    x0, x1 = diff[i], diff[i + 1]
    t = 0.0 if (x1 - x0) == 0 else x0 / (x0 - x1)
    e = fmr[i] + t * (fmr[i + 1] - fmr[i])
    return float(np.clip(e, 0.0, 1.0))


def fnmr_at_fmr(labels, scores, target_fmr: float, n_impostors: int | None = None) -> float:
    """FNMR at a given FMR from the score curve. not-estimable if too few impostors."""
    labels = np.asarray(labels).astype(int)
    if n_impostors is None:
        n_impostors = int((labels == 0).sum())
    need = MIN_IMPOSTORS_FOR.get(target_fmr, 0)
    if n_impostors < need:
        return NOT_ESTIMABLE
    fmr, tpr, _ = _roc(labels, scores)
    fnmr = 1.0 - tpr
    # smallest threshold index with fmr <= target
    ok = np.where(fmr <= target_fmr)[0]
    if len(ok) == 0:
        return NOT_ESTIMABLE
    return float(fnmr[ok[-1]])


def roc_auc(labels, scores) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return NOT_ESTIMABLE
    return float(roc_auc_score(labels, scores))


def all_metrics(labels, scores, fmr_points=(0.01, 0.001)) -> dict:
    labels = np.asarray(labels).astype(int)
    n_imp = int((labels == 0).sum())
    n_gen = int((labels == 1).sum())
    out = {
        "eer": eer(labels, scores),
        "auc": roc_auc(labels, scores),
        "n_genuine": n_gen,
        "n_impostor": n_imp,
    }
    for p in fmr_points:
        out[f"fnmr@fmr={p}"] = fnmr_at_fmr(labels, scores, p, n_imp)
    return out


def worst_and_macro(per_domain: dict[str, dict]) -> dict:
    """Given {domain: metrics}, compute worst-domain EER + macro-mean EER/AUC."""
    eers = [m["eer"] for m in per_domain.values() if np.isfinite(m.get("eer", np.nan))]
    aucs = [m["auc"] for m in per_domain.values() if np.isfinite(m.get("auc", np.nan))]
    return {
        "worst_domain_eer": float(np.max(eers)) if eers else NOT_ESTIMABLE,
        "macro_mean_eer": float(np.mean(eers)) if eers else NOT_ESTIMABLE,
        "macro_mean_auc": float(np.mean(aucs)) if aucs else NOT_ESTIMABLE,
    }


# --------------------------------------------------------------------------- #
# Calibration metrics (spec section 7)                                        #
# --------------------------------------------------------------------------- #
def brier_score(labels, probs) -> float:
    labels = np.asarray(labels, float)
    probs = np.asarray(probs, float)
    return float(np.mean((probs - labels) ** 2))


def log_loss_score(labels, probs, eps: float = 1e-12) -> float:
    labels = np.asarray(labels, int)
    p = np.clip(np.asarray(probs, float), eps, 1 - eps)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def expected_calibration_error(labels, probs, n_bins: int = 10) -> tuple[float, list]:
    """ECE with equal-width bins; also returns the reliability-diagram data
    [(bin_center, mean_pred, empirical_freq, count), ...]."""
    labels = np.asarray(labels, int)
    probs = np.asarray(probs, float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probs)
    diagram = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if m.sum() == 0:
            diagram.append([(lo + hi) / 2, float("nan"), float("nan"), 0])
            continue
        conf = float(probs[m].mean())
        acc = float(labels[m].mean())
        ece += (m.sum() / n) * abs(acc - conf)
        diagram.append([(lo + hi) / 2, conf, acc, int(m.sum())])
    return float(ece), diagram


def calibration_metrics(labels, probs, n_bins: int = 10) -> dict:
    ece, diagram = expected_calibration_error(labels, probs, n_bins)
    return {
        "brier": brier_score(labels, probs),
        "log_loss": log_loss_score(labels, probs),
        "ece": ece,
        "reliability_diagram": diagram,
    }
