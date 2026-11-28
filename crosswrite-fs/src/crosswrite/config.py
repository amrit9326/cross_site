"""Typed configuration models (spec section 4: "reject unknown keys").

We use dataclasses + an explicit from_dict that rejects unknown keys, so a
typo in a YAML config fails loudly instead of being silently ignored.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def _from_dict(cls, data: dict[str, Any]):
    """Build a dataclass from a dict, rejecting unknown keys (recursively)."""
    if not dataclasses.is_dataclass(cls):
        return data
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigError(f"{cls.__name__}: unknown config keys {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name not in data:
            continue
        val = data[name]
        if dataclasses.is_dataclass(f.type) and isinstance(val, dict):
            val = _from_dict(f.type, val)
        kwargs[name] = val
    return cls(**kwargs)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as fh:
        return yaml.safe_load(fh) or {}


# --------------------------------------------------------------------------- #
# Path / environment config (the Kaggle switch)                               #
# --------------------------------------------------------------------------- #
@dataclass
class PathSet:
    data_root: str
    artifacts_root: str
    iam_root: str
    # Per-dataset roots keyed by dataset_id, e.g. {"firemaker": "./data/raw/firemaker"}.
    # Falls back to <data_root>/raw/<dataset_id> when a dataset is absent here.
    dataset_roots: dict = field(default_factory=dict)


@dataclass
class EnvConfig:
    mode: str = "local"  # "local" | "kaggle"
    local: PathSet = field(
        default_factory=lambda: PathSet("./data", "./artifacts", "./data/raw/iam")
    )
    kaggle: PathSet = field(
        default_factory=lambda: PathSet(
            "/kaggle/working/data",
            "/kaggle/working/artifacts",
            "/kaggle/input/iam-handwriting",
        )
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvConfig":
        d = dict(data)
        for key in ("local", "kaggle"):
            if key in d and isinstance(d[key], dict):
                d[key] = _from_dict(PathSet, d[key])
        return _from_dict(cls, d)


# --------------------------------------------------------------------------- #
# Experiment config                                                           #
# --------------------------------------------------------------------------- #
@dataclass
class PairingConfig:
    max_genuine_per_writer: int = 20
    max_impostor_per_writer: int = 40
    hard_impostor_fraction: float = 0.5
    seed: int = 42


@dataclass
class SelectorConfig:
    name: str = "nirfs"            # nirfs | variance | univariate_auc | l1_lr | none
    subset_size: int = 15          # principal NIRFS subset
    # NIRFS component toggles (spec Stage 9) -- for ablations
    use_validity: bool = True
    use_discrimination: bool = True
    use_repeatability: bool = True
    use_nuisance_penalty: bool = True
    use_perturbation: bool = True
    use_redundancy: bool = True
    use_worst_domain: bool = True
    use_bootstrap_consensus: bool = True
    bootstrap_rounds: int = 25
    selection_frequency_threshold: float = 0.6


@dataclass
class ModelConfig:
    name: str = "logreg"           # logreg | svm_linear | svm_rbf | rf | gbm | cnn_embed
    calibration: str = "isotonic"  # platt | isotonic | none


@dataclass
class ExperimentConfig:
    name: str = "smoke"
    protocol: str = "within_dataset"   # within_dataset | lodo | cross_script | evidence | corruption
    datasets: list[str] = field(default_factory=lambda: ["iam"])
    seeds: list[int] = field(default_factory=lambda: [42])
    n_outer_folds: int = 5
    n_inner_folds: int = 3
    max_writers: int | None = None     # cap for fast smoke runs
    max_samples_per_writer: int | None = None
    pairing: PairingConfig = field(default_factory=PairingConfig)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    fmr_operating_points: list[float] = field(default_factory=lambda: [0.01, 0.001])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        d = dict(data)
        nested = {
            "pairing": PairingConfig,
            "selector": SelectorConfig,
            "model": ModelConfig,
        }
        for key, sub in nested.items():
            if key in d and isinstance(d[key], dict):
                d[key] = _from_dict(sub, d[key])
        return _from_dict(cls, d)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
