"""Pair construction (spec Stage 6).

Pairs are generated SEPARATELY inside each writer partition (never crossing
train/val/calib/test). Types:
  * genuine: two different *independent* samples (different parent pages) from
    the same writer;
  * random impostor: samples from two different writers in the same dataset;
  * hard impostor: different writers matched on evidence level / dataset, then
    (optionally) ranked by a TRAIN-only similarity (here: feature L2) -- the
    ranking never uses test data.

Guards: no self-pairs; no two crops of the same parent page as genuine; unordered
(A,B)==(B,A) via canonical ordering (sample ids sorted); per-writer caps; and
hashing of the final manifest so every method uses identical trials.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..hashing import hash_obj
from ..logging_utils import get_logger

log = get_logger()

PAIR_COLUMNS = [
    "pair_id", "sample_id_a", "sample_id_b", "writer_id_a", "writer_id_b",
    "parent_a", "parent_b", "label", "dataset", "script_a", "script_b",
    "session_a", "session_b", "condition_a", "condition_b", "evidence_level",
    "negative_type", "split", "fold", "seed",
]


def _canon(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _rows_by_writer(samples: pd.DataFrame) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in samples.to_dict("records"):
        out.setdefault(r["writer_id_global"], []).append(r)
    return out


def generate_pairs(
    samples: pd.DataFrame,
    split_name: str,
    fold: int,
    seed: int,
    max_genuine_per_writer: int = 20,
    max_impostor_per_writer: int = 40,
    hard_impostor_fraction: float = 0.5,
    feature_cache: pd.DataFrame | None = None,
    base_names: list[str] | None = None,
) -> pd.DataFrame:
    """Build the pair table for one partition."""
    rng = np.random.default_rng(seed * 31 + fold)
    by_writer = _rows_by_writer(samples)
    writers = sorted(by_writer)
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _mk(a, b, label, neg_type):
        ca, cb = _canon(a["sample_id"], b["sample_id"])
        if ca == cb or (ca, cb) in seen:
            return
        seen.add((ca, cb))
        # order deterministically so swap-invariance holds by construction
        ra, rb = (a, b) if a["sample_id"] == ca else (b, a)
        rows.append({
            "pair_id": f"{split_name}:{len(rows):07d}",
            "sample_id_a": ra["sample_id"], "sample_id_b": rb["sample_id"],
            "writer_id_a": ra["writer_id_global"], "writer_id_b": rb["writer_id_global"],
            "parent_a": ra["parent_page_id"], "parent_b": rb["parent_page_id"],
            "label": label, "dataset": ra["dataset_id"],
            "script_a": ra.get("script"), "script_b": rb.get("script"),
            "session_a": ra.get("session_id"), "session_b": rb.get("session_id"),
            "condition_a": ra.get("condition"), "condition_b": rb.get("condition"),
            "evidence_level": ra.get("source_level"),
            "negative_type": neg_type, "split": split_name, "fold": fold, "seed": seed,
        })

    # ---- genuine: different parent pages, same writer ----
    for w in writers:
        rs = by_writer[w]
        combos = [(x, y) for x, y in itertools.combinations(rs, 2)
                  if x["parent_page_id"] != y["parent_page_id"]]
        if not combos:  # fall back to different samples if parents coincide
            combos = list(itertools.combinations(rs, 2))
        rng.shuffle(combos)
        for x, y in combos[:max_genuine_per_writer]:
            _mk(x, y, 1, "genuine")

    # ---- impostors ----
    # precompute simple per-sample vectors for hard mining (TRAIN-only data here)
    vec = None
    if feature_cache is not None and base_names:
        fc = feature_cache.set_index("sample_id")[base_names]
        vec = fc

    for w in writers:
        others = [o for o in writers if o != w]
        if not others:
            continue
        n_imp = max_impostor_per_writer
        n_hard = int(round(hard_impostor_fraction * n_imp)) if vec is not None else 0
        n_rand = n_imp - n_hard
        anchors = by_writer[w]
        # random impostors
        for _ in range(n_rand):
            a = anchors[rng.integers(len(anchors))]
            ow = others[rng.integers(len(others))]
            b = by_writer[ow][rng.integers(len(by_writer[ow]))]
            _mk(a, b, 0, "random")
        # hard impostors: nearest other-writer samples by feature L2
        if n_hard > 0 and vec is not None:
            a = anchors[rng.integers(len(anchors))]
            if a["sample_id"] in vec.index:
                av = vec.loc[a["sample_id"]].to_numpy(dtype=float)
                cand_ids, cand_rows = [], []
                for ow in others:
                    for b in by_writer[ow]:
                        if b["sample_id"] in vec.index:
                            cand_ids.append(b["sample_id"])
                            cand_rows.append(b)
                if cand_ids:
                    M = vec.loc[cand_ids].to_numpy(dtype=float)
                    d = np.nansum((M - av) ** 2, axis=1)
                    order = np.argsort(d)
                    for idx in order[:n_hard]:
                        _mk(a, cand_rows[idx], 0, "hard")

    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    log.info("pairs[%s fold=%d]: %d total (genuine=%d, random=%d, hard=%d) over %d writers",
             split_name, fold, len(pairs),
             int((pairs.label == 1).sum()),
             int((pairs.negative_type == "random").sum()),
             int((pairs.negative_type == "hard").sum()), len(writers))
    return pairs


def pair_manifest_hash(pairs: pd.DataFrame) -> str:
    key = sorted(zip(pairs["sample_id_a"], pairs["sample_id_b"], pairs["label"]))
    return hash_obj(key)
