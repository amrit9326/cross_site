"""Symmetric relational transforms (spec Stage 7).

Given two sample feature vectors a, b, produce a pair feature vector that is
INVARIANT to swapping a<->b (verified by the leakage/integration tests and by
pairing's canonical ordering). Operators:
  * standardized absolute difference |a-b|
  * symmetric log-ratio |log(a/b)| where both > 0
  * elementwise min/max ratio (bounded, symmetric)
These are per-feature symmetric combinations; vector-level distances (cosine,
JS) are added as summary columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe(a):
    return np.asarray(a, dtype=np.float64)


def _dist_summaries(av: np.ndarray, bv: np.ndarray) -> dict:
    """Symmetric distributional distances treating the two standardized feature
    vectors as empirical distributions (spec Stage 7: histogram intersection,
    Jensen-Shannon, Wasserstein, quantile differences)."""
    out = {}
    # min-max normalise jointly so both lie in [0,1] for histogramming
    lo = min(av.min(), bv.min())
    hi = max(av.max(), bv.max())
    rng = (hi - lo) if hi > lo else 1.0
    an = (av - lo) / rng
    bn = (bv - lo) / rng
    bins = np.linspace(0, 1, 11)
    ha, _ = np.histogram(an, bins=bins, density=False)
    hb, _ = np.histogram(bn, bins=bins, density=False)
    pa = ha / (ha.sum() + 1e-12)
    pb = hb / (hb.sum() + 1e-12)
    # histogram intersection (symmetric) -> distance = 1 - intersection
    out["vec__hist_inter_dist"] = float(1.0 - np.minimum(pa, pb).sum())
    # Jensen-Shannon divergence (symmetric, bounded)
    m = 0.5 * (pa + pb)
    def _kl(p, q):
        mask = p > 0
        return float(np.sum(p[mask] * np.log(p[mask] / (q[mask] + 1e-12))))
    out["vec__js_div"] = float(0.5 * _kl(pa, m) + 0.5 * _kl(pb, m))
    # 1-D Wasserstein (symmetric) between the two value sets
    try:
        from scipy.stats import wasserstein_distance
        out["vec__wasserstein"] = float(wasserstein_distance(an, bn))
    except Exception:
        out["vec__wasserstein"] = np.nan
    # quantile differences (symmetric via abs)
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    qa = np.quantile(av, qs)
    qb = np.quantile(bv, qs)
    out["vec__quantile_diff_mean"] = float(np.mean(np.abs(qa - qb)))
    return out


def relational_vector(a: np.ndarray, b: np.ndarray, names: list[str]) -> dict:
    """Return a dict of symmetric relational features for one pair."""
    a = _safe(a)
    b = _safe(b)
    out: dict[str, float] = {}
    absdiff = np.abs(a - b)
    for i, n in enumerate(names):
        out[f"absdiff__{n}"] = float(absdiff[i])
    # symmetric log-ratio where both strictly positive & finite
    with np.errstate(divide="ignore", invalid="ignore"):
        both_pos = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
        lr = np.where(both_pos, np.abs(np.log(np.where(both_pos, a, 1.0)
                                              / np.where(both_pos, b, 1.0))), np.nan)
    for i, n in enumerate(names):
        out[f"logratio__{n}"] = float(lr[i])
    # vector-level summaries (symmetric)
    mask = np.isfinite(a) & np.isfinite(b)
    dist_keys = ["vec__hist_inter_dist", "vec__js_div", "vec__wasserstein",
                 "vec__quantile_diff_mean"]
    if mask.sum() >= 2:
        av, bv = a[mask], b[mask]
        denom = (np.linalg.norm(av) * np.linalg.norm(bv))
        cos = float(np.dot(av, bv) / denom) if denom > 0 else np.nan
        out["vec__cosine_dist"] = float(1.0 - cos) if np.isfinite(cos) else np.nan
        out["vec__l2"] = float(np.linalg.norm(av - bv))
        out["vec__corr_dist"] = float(1.0 - np.corrcoef(av, bv)[0, 1]) if len(av) > 2 else np.nan
        out.update(_dist_summaries(av, bv))
    else:
        for k in ["vec__cosine_dist", "vec__l2", "vec__corr_dist", *dist_keys]:
            out[k] = np.nan
    return out


_VEC_COLS = ["vec__cosine_dist", "vec__l2", "vec__corr_dist",
             "vec__hist_inter_dist", "vec__js_div", "vec__wasserstein",
             "vec__quantile_diff_mean"]


def relational_feature_names(base_names: list[str]) -> list[str]:
    names = [f"absdiff__{n}" for n in base_names]
    names += [f"logratio__{n}" for n in base_names]
    names += list(_VEC_COLS)
    return names


def build_relational_table(
    pairs: pd.DataFrame,
    feature_cache: pd.DataFrame,
    base_names: list[str],
) -> pd.DataFrame:
    """Vectorised-ish construction of the relational table for a set of pairs.

    pairs needs columns: pair_id, sample_id_a, sample_id_b, label, (+ metadata).
    """
    fc = feature_cache.set_index("sample_id")
    feat = fc[base_names]
    A = feat.reindex(pairs["sample_id_a"].values).to_numpy(dtype=np.float64)
    B = feat.reindex(pairs["sample_id_b"].values).to_numpy(dtype=np.float64)

    absdiff = np.abs(A - B)
    with np.errstate(divide="ignore", invalid="ignore"):
        both_pos = (A > 0) & (B > 0) & np.isfinite(A) & np.isfinite(B)
        logr = np.where(both_pos, np.abs(np.log(np.where(both_pos, A, 1.0)
                                                / np.where(both_pos, B, 1.0))), np.nan)

    cols = {}
    for i, n in enumerate(base_names):
        cols[f"absdiff__{n}"] = absdiff[:, i]
    for i, n in enumerate(base_names):
        cols[f"logratio__{n}"] = logr[:, i]

    # vector summaries
    mask = np.isfinite(A) & np.isfinite(B)
    cos = np.full(len(pairs), np.nan)
    l2 = np.full(len(pairs), np.nan)
    corr = np.full(len(pairs), np.nan)
    hist_inter = np.full(len(pairs), np.nan)
    js = np.full(len(pairs), np.nan)
    wass = np.full(len(pairs), np.nan)
    qdiff = np.full(len(pairs), np.nan)
    for r in range(len(pairs)):
        m = mask[r]
        if m.sum() >= 2:
            av, bv = A[r, m], B[r, m]
            denom = np.linalg.norm(av) * np.linalg.norm(bv)
            if denom > 0:
                cos[r] = 1.0 - float(np.dot(av, bv) / denom)
            l2[r] = float(np.linalg.norm(av - bv))
            if m.sum() > 2:
                c = np.corrcoef(av, bv)[0, 1]
                corr[r] = 1.0 - float(c) if np.isfinite(c) else np.nan
            d = _dist_summaries(av, bv)
            hist_inter[r] = d["vec__hist_inter_dist"]
            js[r] = d["vec__js_div"]
            wass[r] = d["vec__wasserstein"]
            qdiff[r] = d["vec__quantile_diff_mean"]
    cols["vec__cosine_dist"] = cos
    cols["vec__l2"] = l2
    cols["vec__corr_dist"] = corr
    cols["vec__hist_inter_dist"] = hist_inter
    cols["vec__js_div"] = js
    cols["vec__wasserstein"] = wass
    cols["vec__quantile_diff_mean"] = qdiff

    rel = pd.DataFrame(cols, index=pairs.index)
    # carry identity/metadata columns needed downstream
    for c in ["pair_id", "label", "writer_id_a", "writer_id_b", "dataset",
              "split", "fold", "negative_type", "evidence_level",
              "script_a", "script_b", "condition_a", "condition_b",
              "session_a", "session_b"]:
        if c in pairs.columns:
            rel[c] = pairs[c].values
    return rel
