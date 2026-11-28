"""Explanation (spec Stage 11): family- and feature-level evidence, mapped to
meaningful property names. No causal/forensic claims -- algorithmic similarity
evidence only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Algorithmic similarity evidence only. Not a claim of authorship, "
    "personality, physical pen pressure, or forensic certainty."
)


def linear_contributions(model_pipeline, feat_cols: list[str], x_row: np.ndarray) -> dict:
    """Signed standardized contribution per feature for a linear model."""
    try:
        scaler = model_pipeline.named_steps["scale"]
        clf = model_pipeline.named_steps["clf"]
        coef = clf.coef_.ravel()
        xs = scaler.transform(x_row.reshape(1, -1)).ravel()
        contrib = coef * xs
    except Exception:
        return {}
    order = np.argsort(-np.abs(contrib))
    return {feat_cols[i]: float(contrib[i]) for i in order}


def family_rollup(contrib: dict) -> dict:
    """Aggregate feature contributions up to family level (by base-feature
    name after the relational-op prefix)."""
    fam: dict[str, float] = {}
    for name, val in contrib.items():
        base = name.split("__")[-1]
        key = base.split("_")[0]
        fam[key] = fam.get(key, 0.0) + val
    return dict(sorted(fam.items(), key=lambda kv: -abs(kv[1])))
