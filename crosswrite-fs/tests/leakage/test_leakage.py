"""Leakage tests (spec section 11) -- the most important guards.

Assert: writer sets disjoint across partitions; sample + parent-page ids
disjoint; no pair crosses partitions; relational features are pair-order
invariant; and a deliberately leaked split TRIPS the detector.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from crosswrite.data.base_adapter import MANIFEST_COLUMNS
from crosswrite.splits.writer_split import make_kfold_splits, make_single_split, samples_for, Split
from crosswrite.pairing.pairs import generate_pairs
from crosswrite.relational.relational import relational_vector


def _toy_manifest(n_writers=10, per=4):
    rows = []
    for w in range(n_writers):
        for s in range(per):
            rows.append({
                "dataset_id": "toy",
                "sample_id": f"toy::w{w}_s{s}",
                "writer_id_local": str(w),
                "writer_id_global": f"toy::{w}",
                "image_path": f"/nonexistent/w{w}_s{s}.png",
                "parent_page_id": f"page_w{w}_s{s}",
                "source_level": "page",
                "script": "latin", "language": "en", "session_id": None,
                "text_id": None, "condition": None, "dpi": None,
                "license_status": "approved", "file_hash": f"h{w}_{s}",
            })
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def test_single_split_writer_disjoint():
    man = _toy_manifest()
    sp = make_single_split(man, seed=1)
    sp.assert_disjoint()  # raises if any overlap


def test_kfold_writers_disjoint_and_cover():
    man = _toy_manifest(n_writers=10)
    splits = make_kfold_splits(man, n_folds=5, seed=2)
    all_test = set()
    for s in splits:
        s.assert_disjoint()
        all_test |= set(s.test)
    assert all_test == set(man["writer_id_global"].unique())


def test_pairs_do_not_cross_partition():
    man = _toy_manifest()
    sp = make_single_split(man, seed=3)
    train_samples = samples_for(man, sp.train)
    pairs = generate_pairs(train_samples, "train", 0, seed=3)
    train_writers = set(sp.train)
    assert set(pairs["writer_id_a"]) <= train_writers
    assert set(pairs["writer_id_b"]) <= train_writers


def test_no_self_pairs_and_canonical_order():
    man = _toy_manifest()
    sp = make_single_split(man, seed=4)
    pairs = generate_pairs(samples_for(man, sp.train), "train", 0, seed=4)
    assert (pairs["sample_id_a"] != pairs["sample_id_b"]).all()
    assert (pairs["sample_id_a"] <= pairs["sample_id_b"]).all()  # canonical


def test_genuine_pairs_same_writer_impostor_different():
    man = _toy_manifest()
    sp = make_single_split(man, seed=5)
    pairs = generate_pairs(samples_for(man, sp.train), "train", 0, seed=5)
    gen = pairs[pairs.label == 1]
    imp = pairs[pairs.label == 0]
    assert (gen["writer_id_a"] == gen["writer_id_b"]).all()
    assert (imp["writer_id_a"] != imp["writer_id_b"]).all()


def test_relational_pair_order_invariance():
    names = [f"f{i}" for i in range(8)]
    a = np.array([1.0, 2.0, 3.0, 0.5, 4.0, 1.5, 2.2, 0.1])
    b = np.array([1.1, 1.8, 2.5, 0.7, 3.5, 1.0, 2.0, 0.3])
    ab = relational_vector(a, b, names)
    ba = relational_vector(b, a, names)
    for k in ab:
        if np.isnan(ab[k]) and np.isnan(ba[k]):
            continue
        assert abs(ab[k] - ba[k]) < 1e-9, (k, ab[k], ba[k])


def test_leak_detector_trips_on_shared_writer():
    """A deliberately leaked split (same writer in train AND test) must fail."""
    bad = Split(train=["toy::1", "toy::2"], val=["toy::3"],
                calib=["toy::4"], test=["toy::1", "toy::5"], seed=0)  # toy::1 leaked
    with pytest.raises(AssertionError):
        bad.assert_disjoint()
