"""Dataset + image audit (spec Stage 2) with the PASS gate.

Checks: unreadable/blank images, exact duplicates (SHA-256), extreme
dimensions, writers with < 2 usable samples, and basic foreground density.
Emits a report with status PASS / PASS_WITH_WARNINGS / FAIL. No later stage
runs unless status is PASS or PASS_WITH_WARNINGS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger

log = get_logger()

MIN_SAMPLES_PER_WRITER = 2
MIN_FOREGROUND_FRAC = 0.002      # below this: effectively blank
MAX_PIXELS = 50_000_000          # decompression-bomb guard


@dataclass
class AuditReport:
    dataset_id: str
    status: str                  # PASS | PASS_WITH_WARNINGS | FAIL
    n_images: int
    n_writers: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    excluded_sample_ids: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return self.status in ("PASS", "PASS_WITH_WARNINGS")

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "status": self.status,
            "n_images": self.n_images,
            "n_writers": self.n_writers,
            "warnings": self.warnings,
            "errors": self.errors,
            "stats": self.stats,
            "n_excluded": len(self.excluded_sample_ids),
        }


def _load_gray(path: str):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img


def audit_manifest(manifest: pd.DataFrame) -> tuple[AuditReport, pd.DataFrame]:
    """Audit a manifest; return (report, cleaned_manifest).

    cleaned_manifest has unusable rows and writers-with-<2-samples removed.
    """
    dataset_id = manifest["dataset_id"].iloc[0] if len(manifest) else "unknown"
    warnings: list[str] = []
    errors: list[str] = []
    excluded: list[str] = []

    rows = manifest.to_dict("records")
    keep: list[dict] = []
    seen_hashes: dict[str, str] = {}
    fg_fracs: list[float] = []
    dims: list[tuple[int, int]] = []

    for r in rows:
        sid = r["sample_id"]
        # exact duplicate by content hash
        fh = r.get("file_hash")
        if fh and fh in seen_hashes:
            warnings.append(f"duplicate_bytes:{sid}~{seen_hashes[fh]}")
            excluded.append(sid)
            continue

        img = _load_gray(r["image_path"])
        if img is None:
            errors.append(f"unreadable:{sid}")
            excluded.append(sid)
            continue
        h, w = img.shape[:2]
        if h * w > MAX_PIXELS:
            warnings.append(f"oversize:{sid}:{h}x{w}")
            excluded.append(sid)
            continue
        # foreground fraction (ink darker than Otsu-ish midpoint)
        thr = max(1, int(img.mean()) - 10)
        fg = float((img < thr).mean())
        if fg < MIN_FOREGROUND_FRAC:
            warnings.append(f"blank:{sid}:fg={fg:.4f}")
            excluded.append(sid)
            continue

        if fh:
            seen_hashes[fh] = sid
        fg_fracs.append(fg)
        dims.append((h, w))
        keep.append(r)

    cleaned = pd.DataFrame(keep, columns=manifest.columns)

    # writers with < 2 usable samples cannot form genuine pairs
    counts = cleaned.groupby("writer_id_global").size()
    too_few = counts[counts < MIN_SAMPLES_PER_WRITER].index.tolist()
    if too_few:
        warnings.append(f"writers_with_<2_samples:{len(too_few)}")
        drop_ids = cleaned[cleaned["writer_id_global"].isin(too_few)]["sample_id"].tolist()
        excluded.extend(drop_ids)
        cleaned = cleaned[~cleaned["writer_id_global"].isin(too_few)].reset_index(drop=True)

    n_writers = cleaned["writer_id_global"].nunique()
    stats = {
        "fg_frac_mean": float(np.mean(fg_fracs)) if fg_fracs else 0.0,
        "fg_frac_min": float(np.min(fg_fracs)) if fg_fracs else 0.0,
        "median_dim": [int(np.median([d[0] for d in dims])), int(np.median([d[1] for d in dims]))]
        if dims
        else [0, 0],
        "n_duplicate_excluded": sum(w.startswith("duplicate_bytes") for w in warnings),
    }

    if errors:
        status = "FAIL"
    elif warnings:
        status = "PASS_WITH_WARNINGS"
    else:
        status = "PASS"

    # A dataset with zero usable writers or <2 writers can't do verification
    if n_writers < 2:
        status = "FAIL"
        errors.append(f"insufficient_writers:{n_writers}")

    report = AuditReport(
        dataset_id=dataset_id,
        status=status,
        n_images=len(cleaned),
        n_writers=n_writers,
        warnings=warnings[:200],
        errors=errors[:200],
        stats=stats,
        excluded_sample_ids=excluded,
    )
    log.info("Audit %s: status=%s images=%d writers=%d warnings=%d errors=%d",
             dataset_id, status, len(cleaned), n_writers, len(warnings), len(errors))
    return report, cleaned
