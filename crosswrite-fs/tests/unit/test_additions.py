"""Tests for the gap-closing additions: all 8 selectors + calibration metrics
+ the new distributional relational ops."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from crosswrite.selection.baselines import SELECTORS
from crosswrite.evaluation.metrics import (brier_score, log_loss_score,
                                           expected_calibration_error,
                                           calibration_metrics)
from crosswrite.relational.relational import relational_vector, relational_feature_names


def _toy_classification(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 20))
    y = rng.integers(0, 2, n)
    X[:, 0] += y * 1.5
    X[:, 5] += y * 1.2
    X[:, 9] -= y * 1.0
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
    df["label"] = y
    return df, [f"f{i}" for i in range(20)]


def test_all_eight_selectors_run_and_find_signal():
    df, cols = _toy_classification()
    informative = {"f0", "f5", "f9"}
    for name, fn in SELECTORS.items():
        sel = fn(df, cols, k=6)
        assert len(sel) == 6, (name, len(sel))
        # each selector should recover at least 2 of 3 planted features
        assert len(set(sel) & informative) >= 2, (name, sel)


def test_no_selector_is_a_stub():
    df, cols = _toy_classification()
    for name, fn in SELECTORS.items():
        # must not raise NotImplementedError
        fn(df, cols, k=5)


def test_brier_and_logloss_perfect_vs_bad():
    labels = np.array([1, 1, 0, 0])
    good = np.array([0.99, 0.98, 0.02, 0.01])
    bad = np.array([0.01, 0.02, 0.98, 0.99])
    assert brier_score(labels, good) < brier_score(labels, bad)
    assert log_loss_score(labels, good) < log_loss_score(labels, bad)


def test_ece_low_for_calibrated():
    rng = np.random.default_rng(0)
    probs = rng.random(2000)
    labels = (rng.random(2000) < probs).astype(int)  # perfectly calibrated by construction
    ece, diagram = expected_calibration_error(labels, probs, n_bins=10)
    assert ece < 0.06, ece
    assert len(diagram) == 10


def test_distributional_ops_present_and_symmetric():
    names = [f"f{i}" for i in range(12)]
    a = np.linspace(0.5, 4.0, 12)
    b = np.linspace(0.6, 3.5, 12)[::-1].copy()
    ab = relational_vector(a, b, names)
    ba = relational_vector(b, a, names)
    for k in ["vec__hist_inter_dist", "vec__js_div", "vec__wasserstein",
              "vec__quantile_diff_mean"]:
        assert k in ab
        assert abs(ab[k] - ba[k]) < 1e-9, (k, ab[k], ba[k])


def test_relational_names_include_distributional():
    names = relational_feature_names([f"b{i}" for i in range(5)])
    for k in ["vec__js_div", "vec__wasserstein", "vec__hist_inter_dist",
              "vec__quantile_diff_mean"]:
        assert k in names
