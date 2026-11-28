"""Writer-first partitioning (spec Stage 3) -- the leakage backbone.

CRITICAL RULE: partition WRITER IDENTITIES first, then everything derived
(samples, regions, pairs) inherits that partition. All of a writer's images
live in exactly one partition. The test writer set is immutable + hashed.

We provide:
  * a single train/val/calib/test split (for smoke / quick runs);
  * K writer-disjoint outer folds (protocol P1);
  * leave-one-dataset-out grouping (protocol P2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..hashing import hash_obj
from ..logging_utils import get_logger

log = get_logger()


@dataclass
class Split:
    """A writer-level partition. Values are lists of writer_id_global."""
    train: list[str]
    val: list[str]
    calib: list[str]
    test: list[str]
    seed: int
    fold: int = 0
    test_hash: str = ""

    def __post_init__(self):
        # immutability guard: hash the (sorted) test writer set
        self.test_hash = hash_obj(sorted(self.test))

    def assert_disjoint(self) -> None:
        sets = {
            "train": set(self.train),
            "val": set(self.val),
            "calib": set(self.calib),
            "test": set(self.test),
        }
        names = list(sets)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                overlap = sets[a] & sets[b]
                if overlap:
                    raise AssertionError(
                        f"Writer leakage between {a} and {b}: {sorted(overlap)[:5]}"
                    )

    def partition_of(self, writer: str) -> str | None:
        for name in ("train", "val", "calib", "test"):
            if writer in set(getattr(self, name)):
                return name
        return None


def _writers(manifest: pd.DataFrame) -> list[str]:
    return sorted(manifest["writer_id_global"].unique().tolist())


def make_single_split(
    manifest: pd.DataFrame,
    seed: int = 42,
    frac_train: float = 0.6,
    frac_val: float = 0.15,
    frac_calib: float = 0.1,
) -> Split:
    """Deterministic writer-level split: train/val/calib/test."""
    writers = _writers(manifest)
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(writers))
    n = len(perm)
    n_tr = int(round(frac_train * n))
    n_va = int(round(frac_val * n))
    n_ca = int(round(frac_calib * n))
    # guarantee >=1 writer per partition when possible
    n_tr = max(n_tr, 1)
    train = perm[:n_tr]
    val = perm[n_tr:n_tr + n_va]
    calib = perm[n_tr + n_va:n_tr + n_va + n_ca]
    test = perm[n_tr + n_va + n_ca:]
    if not test:  # tiny datasets: borrow from train
        test = [train.pop()]
    split = Split(train=train, val=val, calib=calib, test=test, seed=seed)
    split.assert_disjoint()
    log.info("Single split (seed=%d): train=%d val=%d calib=%d test=%d",
             seed, len(train), len(val), len(calib), len(test))
    return split


def make_kfold_splits(
    manifest: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    frac_val_within_train: float = 0.2,
    frac_calib_within_train: float = 0.15,
) -> list[Split]:
    """K writer-disjoint outer folds (protocol P1). Each fold's test = one
    chunk of writers; the remaining writers are split into train/val/calib."""
    writers = _writers(manifest)
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(writers))
    n = len(perm)
    k = min(n_folds, n)  # never more folds than writers
    if k < n_folds:
        log.warning("Reducing folds from %d to %d (only %d writers).", n_folds, k, n)
    chunks = [perm[i::k] for i in range(k)]  # round-robin for balance

    splits: list[Split] = []
    for fold in range(k):
        test = chunks[fold]
        rest = [w for i, c in enumerate(chunks) if i != fold for w in c]
        rrng = np.random.default_rng(seed * 1000 + fold)
        rest = list(rrng.permutation(rest))
        n_va = int(round(frac_val_within_train * len(rest)))
        n_ca = int(round(frac_calib_within_train * len(rest)))
        val = rest[:n_va]
        calib = rest[n_va:n_va + n_ca]
        train = rest[n_va + n_ca:]
        if not train:
            train = [rest[-1]]
        split = Split(train=train, val=val, calib=calib, test=test, seed=seed, fold=fold)
        split.assert_disjoint()
        splits.append(split)
    log.info("Made %d writer-disjoint outer folds (seed=%d).", len(splits), seed)
    return splits


def samples_for(manifest: pd.DataFrame, writers: list[str]) -> pd.DataFrame:
    """Rows belonging to the given writer set."""
    return manifest[manifest["writer_id_global"].isin(set(writers))].reset_index(drop=True)
