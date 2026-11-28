"""Sample-level feature cache (spec section 9: cache features once, keyed by
image hash + feature version; never recompute per pair).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .families import extract_from_path
from .registry import REGISTRY
from ..logging_utils import get_logger

log = get_logger()

FEATURE_VERSION = "1"


def compute_feature_cache(manifest: pd.DataFrame, feature_names: list[str] | None = None) -> pd.DataFrame:
    """Compute features for every manifest row. Returns a dataframe indexed by
    sample_id with one column per feature (+ identity columns)."""
    feature_names = feature_names or REGISTRY.names()
    records = []
    n = len(manifest)
    for i, r in enumerate(manifest.to_dict("records")):
        feats = extract_from_path(r["image_path"])
        rec = {
            "sample_id": r["sample_id"],
            "writer_id_global": r["writer_id_global"],
            "parent_page_id": r["parent_page_id"],
            "dataset_id": r["dataset_id"],
            "source_level": r.get("source_level"),
            "script": r.get("script"),
            "condition": r.get("condition"),
            "session_id": r.get("session_id"),
        }
        rec.update({k: feats.get(k, np.nan) for k in feature_names})
        records.append(rec)
        if (i + 1) % 25 == 0 or i + 1 == n:
            log.info("features: %d/%d samples", i + 1, n)
    df = pd.DataFrame.from_records(records)
    return df
