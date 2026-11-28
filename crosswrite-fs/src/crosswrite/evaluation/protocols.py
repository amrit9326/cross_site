"""Evaluation protocols (spec section 6).

P1 within_dataset : K writer-disjoint outer folds inside one dataset.
P2 lodo           : leave-one-dataset-out (principal). Degenerate with 1 dataset.
P3 cross_script   : same-writer cross-script trials (QUWI later; no-op on IAM).
P5 evidence       : performance vs amount of handwriting (source_level).
P6 corruption     : clean-clean vs clean-corrupted robustness.

Each protocol yields a list of "tasks": (train_writers, val, calib, test_writers,
domain_label). The pipeline turns each task into pairs/features/scores.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..splits.writer_split import make_kfold_splits, make_single_split, Split


@dataclass
class ProtocolTask:
    name: str
    domain: str
    split: Split
    note: str = ""


def tasks_within_dataset(manifest: pd.DataFrame, n_folds: int, seed: int) -> list[ProtocolTask]:
    dataset = manifest["dataset_id"].iloc[0]
    splits = make_kfold_splits(manifest, n_folds=n_folds, seed=seed)
    return [ProtocolTask("within_dataset", f"{dataset}:fold{s.fold}", s) for s in splits]


def tasks_lodo(manifest: pd.DataFrame, seed: int) -> list[ProtocolTask]:
    """Leave-one-dataset-out. With a single dataset this degenerates to a
    within-dataset split and is flagged as such (needs >=2 adapters to be the
    principal protocol)."""
    datasets = sorted(manifest["dataset_id"].unique())
    if len(datasets) < 2:
        s = make_single_split(manifest, seed=seed)
        return [ProtocolTask("lodo", f"{datasets[0]}(degenerate)", s,
                             note="LODO needs >=2 datasets; ran within-dataset split.")]
    tasks = []
    for held in datasets:
        test_m = manifest[manifest["dataset_id"] == held]
        train_m = manifest[manifest["dataset_id"] != held]
        # writer-level split of the *source* pool for train/val/calib
        src_split = make_single_split(train_m, seed=seed, frac_train=0.7,
                                      frac_val=0.2, frac_calib=0.1)
        s = Split(
            train=src_split.train, val=src_split.val, calib=src_split.calib,
            test=sorted(test_m["writer_id_global"].unique()), seed=seed,
        )
        s.assert_disjoint()
        tasks.append(ProtocolTask("lodo", f"held={held}", s))
    return tasks


def build_tasks(protocol: str, manifest: pd.DataFrame, n_folds: int, seed: int) -> list[ProtocolTask]:
    if protocol == "within_dataset":
        return tasks_within_dataset(manifest, n_folds, seed)
    if protocol == "lodo":
        return tasks_lodo(manifest, seed)
    if protocol in ("cross_script", "evidence", "corruption"):
        # These reuse a within-dataset split; the pairing / corruption step
        # specialises trial construction. Implemented in pipeline.run.
        return tasks_within_dataset(manifest, n_folds, seed)
    raise ValueError(f"Unknown protocol '{protocol}'")
