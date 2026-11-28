"""Automated tables + figures (spec section 12). Reads saved predictions and a
run manifest; writes CSV tables and PNG figures. Matplotlib only (headless).

Generates a useful subset of the spec's 14 outputs from v1 data:
  * results table (per-domain EER/AUC/FNMR + aggregate)
  * NIRFS selection-frequency table
  * DET curve, ROC curve (with per-domain lines)
  * reliability diagram
  * feature-count-vs-EER (if Pareto runs present)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation.metrics import _roc
from ..io_utils import read_json, write_table
from ..logging_utils import get_logger

log = get_logger()


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def results_table(manifest: dict) -> pd.DataFrame:
    rows = []
    for dom, m in manifest["per_domain_metrics"].items():
        rows.append({
            "domain": dom,
            "eer": m.get("eer"),
            "eer_ci_lo": (m.get("eer_ci") or [None, None])[0],
            "eer_ci_hi": (m.get("eer_ci") or [None, None])[1],
            "auc": m.get("auc"),
            "fnmr@1%": m.get("fnmr@fmr=0.01"),
            "fnmr@0.1%": m.get("fnmr@fmr=0.001"),
            "brier": m.get("brier"),
            "ece": m.get("ece"),
            "n_genuine": m.get("n_genuine"),
            "n_impostor": m.get("n_impostor"),
        })
    df = pd.DataFrame(rows)
    agg = manifest.get("aggregate", {})
    log.info("results: worst_domain_eer=%s macro_eer=%s",
             agg.get("worst_domain_eer"), agg.get("macro_mean_eer"))
    return df


def selection_frequency_table(manifest: dict) -> pd.DataFrame:
    rows = []
    for dom, sel in manifest.get("selected_features", {}).items():
        freq = sel.get("selection_frequency", {})
        for feat, f in sorted(freq.items(), key=lambda kv: -kv[1])[:40]:
            rows.append({"domain": dom, "feature": feat, "selection_frequency": f,
                         "selected": feat in sel.get("selected", [])})
    return pd.DataFrame(rows)


def plot_det_roc(predictions: pd.DataFrame, out_dir: Path, run_id: str):
    plt = _mpl()
    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    fig_det, ax_det = plt.subplots(figsize=(5, 5))
    for dom, g in predictions.groupby("domain"):
        fmr, tpr, _ = _roc(g["label"].to_numpy(), g["score"].to_numpy())
        fnmr = 1 - tpr
        ax_roc.plot(fmr, tpr, label=str(dom), lw=1)
        ax_det.plot(fmr, fnmr, label=str(dom), lw=1)
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.5)
    ax_roc.set(xlabel="FMR", ylabel="1 - FNMR (TPR)", title="ROC")
    ax_roc.legend(fontsize=6)
    ax_det.plot([0, 1], [0, 1], "k--", lw=0.5)
    ax_det.set(xlabel="FMR", ylabel="FNMR", title="DET", xscale="log", yscale="log")
    ax_det.legend(fontsize=6)
    fig_roc.tight_layout(); fig_det.tight_layout()
    fig_roc.savefig(out_dir / f"roc_{run_id}.png", dpi=120)
    fig_det.savefig(out_dir / f"det_{run_id}.png", dpi=120)
    plt.close("all")


def plot_reliability(manifest: dict, out_dir: Path, run_id: str):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.5, label="perfect")
    for dom, m in manifest["per_domain_metrics"].items():
        diagram = m.get("reliability_diagram")
        if not diagram:
            continue
        d = np.array([[row[1], row[2]] for row in diagram if np.isfinite(row[1])])
        if len(d):
            ax.plot(d[:, 0], d[:, 1], marker="o", ms=3, lw=1, label=str(dom))
    ax.set(xlabel="mean predicted prob", ylabel="empirical freq", title="Reliability")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / f"reliability_{run_id}.png", dpi=120)
    plt.close("all")


def generate_all(env, run_id: str) -> dict:
    """Entry point: read artifacts for a run_id and emit tables + figures."""
    manifest = read_json(env.run_manifests_dir / f"{run_id}.json")
    out = env.reports_dir
    out.mkdir(parents=True, exist_ok=True)

    rt = results_table(manifest)
    write_table(out / f"results_{run_id}", rt)
    sft = selection_frequency_table(manifest)
    if len(sft):
        write_table(out / f"selection_freq_{run_id}", sft)

    made = {"results_table": True, "selection_freq_table": bool(len(sft))}
    # figures need the predictions file
    from ..io_utils import read_table
    try:
        preds = read_table(env.predictions_dir / f"predictions_{run_id}")
        plot_det_roc(preds, out, run_id)
        made["det_roc"] = True
    except Exception as e:  # noqa: BLE001
        log.warning("Could not plot DET/ROC: %s", e)
        made["det_roc"] = False
    try:
        plot_reliability(manifest, out, run_id)
        made["reliability"] = True
    except Exception as e:  # noqa: BLE001
        log.warning("Could not plot reliability: %s", e)
        made["reliability"] = False
    log.info("Reports for %s -> %s : %s", run_id, out, made)
    return made
