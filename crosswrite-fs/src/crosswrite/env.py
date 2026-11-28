"""Environment / path resolution -- the single source of truth for where
data and artifacts live. This is the ONE place that knows about Kaggle vs
local, so moving between the two is a config flip, not a code change.
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import EnvConfig, PathSet, load_yaml
from .logging_utils import get_logger

log = get_logger()


class Env:
    """Resolved paths for the active mode."""

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.mode = cfg.mode
        paths: PathSet = getattr(cfg, cfg.mode)
        self.data_root = Path(paths.data_root)
        self.artifacts_root = Path(paths.artifacts_root)
        self.iam_root = Path(paths.iam_root)
        self._dataset_roots = dict(getattr(paths, "dataset_roots", {}) or {})

    def dataset_root(self, dataset_id: str) -> Path:
        """Resolve the raw-data root for a dataset.

        Priority: explicit dataset_roots[<id>]  ->  iam_root (for iam)  ->
        <data_root>/raw/<id> (default convention, also where synthetic lives).
        """
        if dataset_id in self._dataset_roots:
            return Path(self._dataset_roots[dataset_id])
        if dataset_id == "iam":
            return self.iam_root
        if dataset_id == "synthetic":
            return self.data_root / "synthetic"
        return self.data_root / "raw" / dataset_id

    # Derived locations ----------------------------------------------------- #
    @property
    def manifests_dir(self) -> Path:
        return self.data_root / "manifests"

    @property
    def cache_dir(self) -> Path:
        return self.data_root / "cache"

    @property
    def pairs_dir(self) -> Path:
        return self.data_root / "pairs"

    @property
    def predictions_dir(self) -> Path:
        return self.artifacts_root / "predictions"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_root / "models"

    @property
    def run_manifests_dir(self) -> Path:
        return self.artifacts_root / "run_manifests"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_root / "reports"

    def ensure_dirs(self) -> None:
        """Create all writable output dirs. Never touches read-only inputs."""
        for d in (
            self.data_root,
            self.manifests_dir,
            self.cache_dir,
            self.pairs_dir,
            self.artifacts_root,
            self.predictions_dir,
            self.models_dir,
            self.run_manifests_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "data_root": str(self.data_root),
            "artifacts_root": str(self.artifacts_root),
            "iam_root": str(self.iam_root),
            "iam_root_exists": self.iam_root.exists(),
        }


def detect_mode() -> str:
    """Auto-detect: Kaggle sets KAGGLE_KERNEL_RUN_TYPE / has /kaggle/input."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").exists():
        return "kaggle"
    return "local"


def load_env(config_path: str | Path | None = None, mode: str | None = None) -> Env:
    """Load env config from YAML (if given), apply mode override / auto-detect."""
    data = load_yaml(config_path) if config_path else {}
    cfg = EnvConfig.from_dict(data)
    if mode is not None:
        cfg.mode = mode
    elif not data.get("mode"):
        cfg.mode = detect_mode()
    env = Env(cfg)
    log.info("Environment resolved: %s", env.describe())
    return env
