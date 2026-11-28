"""CrossWrite-FS -- Kaggle entrypoint.

HOW TO USE ON KAGGLE
--------------------
1. Create a new Kaggle Notebook. Add this repo (or paste src/ + this file).
2. Add the IAM Handwriting dataset as an input. Then run the first cell below
   to SEE the real folder layout, and set `iam_root` in configs/env.yaml (or
   the IAM_ROOT override here) to match it.
3. Enable GPU if you plan to run the cnn_embed model.
4. Set MODE = "kaggle" and EXPERIMENT below, then run.

HOW TO USE LOCALLY (for development / tests)
--------------------------------------------
    python kaggle_entry.py            # runs the smoke experiment on synthetic data
No download needed: the smoke config uses a self-generated synthetic dataset.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# --- make src importable whether run as a file or pasted into a notebook ---
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SRC = HERE / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from crosswrite.config import ExperimentConfig, load_yaml          # noqa: E402
from crosswrite.env import load_env                                 # noqa: E402
from crosswrite.logging_utils import get_logger                    # noqa: E402
from crosswrite.data.synthetic_adapter import build_synthetic_dataset  # noqa: E402
from crosswrite.pipelines import run_experiment                    # noqa: E402

log = get_logger()

# --------------------------------------------------------------------------- #
# CONFIG BLOCK -- the only things you normally edit                           #
# --------------------------------------------------------------------------- #
MODE = os.environ.get("CW_MODE", None)          # None = auto-detect; or "local"/"kaggle"
EXPERIMENT = os.environ.get("CW_EXP", "smoke")  # "smoke" (synthetic) or "core" (IAM)
IAM_ROOT_OVERRIDE = os.environ.get("CW_IAM_ROOT", None)  # set to the real /kaggle/input/... path
ENV_CONFIG = HERE / "configs" / "env.yaml"
EXP_CONFIG = HERE / "configs" / "experiments" / f"{EXPERIMENT}.yaml"


def inspect_kaggle_inputs():
    """Run this FIRST on Kaggle to discover the attached dataset layout."""
    base = Path("/kaggle/input")
    if not base.exists():
        log.info("No /kaggle/input (not on Kaggle).")
        return
    for ds in sorted(base.iterdir()):
        log.info("INPUT DATASET: %s", ds)
        for p in list(ds.rglob("*"))[:25]:
            log.info("   %s", p)


def main():
    env = load_env(ENV_CONFIG, mode=MODE)
    if IAM_ROOT_OVERRIDE:
        env.iam_root = Path(IAM_ROOT_OVERRIDE)
        log.info("IAM root overridden -> %s", env.iam_root)
    env.ensure_dirs()

    exp = ExperimentConfig.from_dict(load_yaml(EXP_CONFIG))

    # synthetic data is generated on the fly for the smoke experiment
    if "synthetic" in exp.datasets:
        build_synthetic_dataset(env.data_root / "synthetic",
                                n_writers=14, samples_per_writer=4, seed=0)

    manifest = run_experiment(env, exp)
    log.info("Aggregate results: %s", manifest["aggregate"])
    return manifest


if __name__ == "__main__":
    # On Kaggle, uncomment to inspect inputs before the first real run:
    # inspect_kaggle_inputs()
    main()
