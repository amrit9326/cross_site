"""Integration + metric tests (spec section 11).

End-to-end on a tiny synthetic dataset, reproducibility, and metric sanity on
trusted toy examples.
"""
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from crosswrite.config import ExperimentConfig, load_yaml
from crosswrite.env import load_env
from crosswrite.data.synthetic_adapter import build_synthetic_dataset
from crosswrite.pipelines import run_experiment
from crosswrite.evaluation.metrics import eer, roc_auc, fnmr_at_fmr, NOT_ESTIMABLE


def test_eer_perfect_separation():
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    assert eer(labels, scores) < 1e-6


def test_eer_random_is_high():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    scores = rng.random(2000)
    assert abs(eer(labels, scores) - 0.5) < 0.1


def test_auc_perfect():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert abs(roc_auc(labels, scores) - 1.0) < 1e-9


def test_fnmr_not_estimable_when_too_few_impostors():
    labels = np.array([1, 1, 0, 0])      # only 2 impostors
    scores = np.array([0.9, 0.1, 0.8, 0.2])
    v = fnmr_at_fmr(labels, scores, 0.001)   # needs 10000 impostors
    assert np.isnan(v)


def _tiny_exp(mode_dir):
    exp = ExperimentConfig()
    exp.name = "itest"
    exp.protocol = "within_dataset"
    exp.datasets = ["synthetic"]
    exp.seeds = [7]
    exp.n_outer_folds = 2
    exp.selector.name = "nirfs"
    exp.selector.subset_size = 8
    exp.selector.bootstrap_rounds = 5
    exp.model.name = "logreg"
    return exp


def test_end_to_end_runs_and_is_reproducible(tmp_path):
    import yaml
    envcfg = {
        "mode": "local",
        "local": {"data_root": str(tmp_path / "data"),
                  "artifacts_root": str(tmp_path / "artifacts"),
                  "iam_root": str(tmp_path / "iam")},
    }
    cfgpath = tmp_path / "env.yaml"
    cfgpath.write_text(yaml.safe_dump(envcfg))

    def run_once():
        env = load_env(cfgpath, mode="local")
        env.ensure_dirs()
        build_synthetic_dataset(env.data_root / "synthetic", n_writers=10,
                                samples_per_writer=4, seed=0)
        return run_experiment(env, _tiny_exp(tmp_path))

    m1 = run_once()
    m2 = run_once()
    assert m1["status"] == "OK"
    # pipeline learns something on synthetic data
    assert m1["aggregate"]["macro_mean_eer"] < 0.4
    # same seed -> identical selected features per domain
    for dom in m1["selected_features"]:
        assert (m1["selected_features"][dom]["selected"]
                == m2["selected_features"][dom]["selected"])
