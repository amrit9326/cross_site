"""Atomic IO helpers (spec section 9: write-temp-then-rename; Parquet for
tables with a CSV sample; never leave a half-written artifact).

pyarrow/parquet is optional-friendly: if pyarrow is missing we fall back to
CSV so the pipeline still runs (e.g. a minimal local environment).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

try:  # pyarrow is present on Kaggle; degrade gracefully if not
    import pyarrow  # noqa: F401

    _HAVE_PARQUET = True
except Exception:  # pragma: no cover
    _HAVE_PARQUET = False


def _atomic_write(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    _atomic_write(path, lambda t: Path(t).write_text(json.dumps(obj, indent=2, default=str)))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def write_table(path: str | Path, df: pd.DataFrame, csv_sample: int = 50) -> Path:
    """Write a dataframe as Parquet (+ a small CSV sample for humans).

    Returns the path actually written (parquet if available, else csv).
    """
    path = Path(path)
    if _HAVE_PARQUET and path.suffix in ("", ".parquet"):
        pq = path.with_suffix(".parquet")
        _atomic_write(pq, lambda t: df.to_parquet(t, index=False))
        # human-readable sample
        sample = df.head(csv_sample)
        _atomic_write(pq.with_suffix(".sample.csv"), lambda t: sample.to_csv(t, index=False))
        return pq
    csv = path.with_suffix(".csv")
    _atomic_write(csv, lambda t: df.to_csv(t, index=False))
    return csv


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet" and _HAVE_PARQUET:
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    # try both
    pq = path.with_suffix(".parquet")
    if pq.exists() and _HAVE_PARQUET:
        return pd.read_parquet(pq)
    csv = path.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"No table found at {path} (.parquet/.csv)")
