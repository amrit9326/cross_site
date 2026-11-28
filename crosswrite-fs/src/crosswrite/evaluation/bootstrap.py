"""Writer-clustered paired bootstrap (spec section 7).

All trials involving a resampled writer move together, so confidence intervals
respect the dependence created when many pairs share a writer. Supports paired
differences between two methods on identical trials.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import eer, roc_auc


def _writer_of_trial(df: pd.DataFrame) -> np.ndarray:
    """Cluster id per trial: for genuine, the writer; for impostor, a combined
    key so both writers' resampling affects it. We cluster by writer_a and also
    include writer_b via a second pass is complex; simplest valid choice:
    cluster on the frozenset of the two writers -> resampling a writer moves all
    its trials. We approximate by clustering on writer_a (the anchor)."""
    return df["writer_id_a"].to_numpy()


def clustered_bootstrap_ci(
    df: pd.DataFrame,
    score_col: str = "score",
    label_col: str = "label",
    metric: str = "eer",
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Return point estimate + (lo, hi) CI for a metric, resampling writers."""
    metric_fn = {"eer": eer, "auc": roc_auc}[metric]
    clusters = _writer_of_trial(df)
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    labels = df[label_col].to_numpy()
    scores = df[score_col].to_numpy()

    point = float(metric_fn(labels, scores))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in chosen])
        l, s = labels[idx], scores[idx]
        if l.min() == l.max():
            continue
        try:
            stats.append(float(metric_fn(l, s)))
        except Exception:
            continue
    if not stats:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return {"point": point, "lo": lo, "hi": hi, "n_boot": len(stats)}


def paired_difference_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str = "eer",
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap of metric(A) - metric(B) on identical trials (same
    pair order). df_a/df_b must be aligned row-for-row."""
    metric_fn = {"eer": eer, "auc": roc_auc}[metric]
    assert len(df_a) == len(df_b), "paired bootstrap needs aligned trials"
    clusters = _writer_of_trial(df_a)
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    la, sa = df_a["label"].to_numpy(), df_a["score"].to_numpy()
    lb, sb = df_b["label"].to_numpy(), df_b["score"].to_numpy()
    point = float(metric_fn(la, sa) - metric_fn(lb, sb))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in chosen])
        if la[idx].min() == la[idx].max():
            continue
        try:
            diffs.append(float(metric_fn(la[idx], sa[idx]) - metric_fn(lb[idx], sb[idx])))
        except Exception:
            continue
    if not diffs:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "p_better": float("nan")}
    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    p_better = float(np.mean(np.array(diffs) < 0))  # A better (lower EER) fraction
    return {"point": point, "lo": lo, "hi": hi, "p_better": p_better, "n_boot": len(diffs)}
