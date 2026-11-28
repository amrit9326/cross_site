"""Pipeline orchestrator (spec section 5 + 13): wires every stage together and
writes a complete run manifest (spec section 9).

Flow for one experiment:
  ingest -> audit (gate) -> feature cache -> for each protocol task:
    writer-first split -> pairs per partition (train/val/calib/test) ->
    relational tables -> feature selection (NIRFS/baseline, TRAIN only) ->
    fit model -> calibrate (calib partition) -> pick threshold (val) ->
    score test -> metrics + clustered bootstrap CIs
  -> aggregate worst-domain / macro-mean -> run manifest + predictions.
"""
from __future__ import annotations

import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.audit import audit_manifest
from ..calibration.calibrate import Calibrator, pick_threshold
from ..config import ExperimentConfig
from ..data import get_adapter
from ..env import Env
from ..evaluation import bootstrap as bs
from ..evaluation import metrics as M
from ..evaluation.protocols import build_tasks
from ..features import REGISTRY
from ..features.cache import compute_feature_cache, FEATURE_VERSION
from ..hashing import hash_obj, make_run_id
from ..io_utils import write_json, write_table
from ..logging_utils import get_logger, stage
from ..models.classifiers import fit_predict_proba, cnn_embedding_pair_features
from ..pairing.pairs import generate_pairs, pair_manifest_hash
from ..relational.relational import build_relational_table, relational_feature_names
from ..selection.baselines import get_selector
from ..selection.nirfs import run_nirfs

log = get_logger()


def _ingest(env: Env, dataset_id: str, exp: ExperimentConfig) -> pd.DataFrame:
    root = env.dataset_root(dataset_id)
    adapter = get_adapter(dataset_id, root)
    manifest, excl = adapter.build_manifest()
    # optional caps for fast smoke runs
    if exp.max_writers:
        keep = sorted(manifest["writer_id_global"].unique())[: exp.max_writers]
        manifest = manifest[manifest["writer_id_global"].isin(keep)]
    if exp.max_samples_per_writer:
        manifest = (manifest.groupby("writer_id_global", group_keys=False)
                    .apply(lambda g: g.head(exp.max_samples_per_writer)))
    manifest = manifest.reset_index(drop=True)
    write_table(env.manifests_dir / f"{dataset_id}_manifest", manifest)
    write_table(env.manifests_dir / f"{dataset_id}_exclusions", excl)
    log.info("Ingested %s: %d samples, %d writers (%d exclusions)",
             dataset_id, len(manifest), manifest["writer_id_global"].nunique(), len(excl))
    return manifest


def _partition_pairs(samples_all, split, exp, feature_cache, base_names):
    """Build pair tables for each partition from that partition's writers."""
    from ..splits.writer_split import samples_for
    out = {}
    for name, writers in [("train", split.train), ("val", split.val),
                          ("calib", split.calib), ("test", split.test)]:
        s = samples_for(samples_all, writers)
        if len(s) == 0:
            out[name] = None
            continue
        p = generate_pairs(
            s, split_name=name, fold=split.fold, seed=exp.pairing.seed,
            max_genuine_per_writer=exp.pairing.max_genuine_per_writer,
            max_impostor_per_writer=exp.pairing.max_impostor_per_writer,
            hard_impostor_fraction=exp.pairing.hard_impostor_fraction if name == "train" else 0.0,
            feature_cache=feature_cache if name == "train" else None,
            base_names=base_names if name == "train" else None,
        )
        out[name] = p
    return out


def run_experiment(env: Env, exp: ExperimentConfig) -> dict:
    t0 = time.time()
    env.ensure_dirs()
    config_hash = hash_obj(exp.to_dict())
    run_id = make_run_id(config_hash)
    log.info("RUN %s  protocol=%s datasets=%s model=%s selector=%s",
             run_id, exp.protocol, exp.datasets, exp.model.name, exp.selector.name)

    base_names = REGISTRY.names()
    rel_names = relational_feature_names(base_names)

    # ---- ingest + audit + feature cache per dataset ----
    manifests, caches, audits = [], [], {}
    for ds in exp.datasets:
        with stage(f"ingest+audit {ds}"):
            man = _ingest(env, ds, exp)
            report, man = audit_manifest(man)
            audits[ds] = report.to_dict()
            if not report.ok():
                raise RuntimeError(f"Audit FAILED for {ds}: {report.errors[:3]}")
        with stage(f"features {ds}"):
            fc = compute_feature_cache(man, base_names)
            write_table(env.cache_dir / f"{ds}_features_v{FEATURE_VERSION}", fc)
        manifests.append(man)
        caches.append(fc)
    manifest = pd.concat(manifests, ignore_index=True)
    feature_cache = pd.concat(caches, ignore_index=True)
    path_lookup = dict(zip(manifest["sample_id"], manifest["image_path"]))

    # ---- protocol tasks ----
    seed = exp.seeds[0]
    tasks = build_tasks(exp.protocol, manifest, exp.n_outer_folds, seed)

    per_domain: dict[str, dict] = {}
    all_predictions = []
    selections = {}

    for task in tasks:
        with stage(f"task {task.domain}"):
            split = task.split
            split.assert_disjoint()
            samples_all = manifest
            pairs = _partition_pairs(samples_all, split, exp, feature_cache, base_names)
            if pairs["train"] is None or pairs["test"] is None:
                log.warning("Skipping %s: missing train/test pairs.", task.domain)
                continue

            # relational tables (or CNN-embedding features)
            if exp.model.name == "cnn_embed":
                rel_train = cnn_embedding_pair_features(pairs["train"], path_lookup)
                rel_test = cnn_embedding_pair_features(pairs["test"], path_lookup)
                rel_calib = (cnn_embedding_pair_features(pairs["calib"], path_lookup)
                             if pairs["calib"] is not None else None)
                feat_cols = [c for c in rel_train.columns if c.startswith("emb_")]
                model_name = "logreg"  # classify embedding-diff features
            else:
                rel_train = build_relational_table(pairs["train"], feature_cache, base_names)
                rel_test = build_relational_table(pairs["test"], feature_cache, base_names)
                rel_calib = (build_relational_table(pairs["calib"], feature_cache, base_names)
                             if pairs["calib"] is not None else None)
                feat_cols = rel_names
                model_name = exp.model.name

            # ---- feature selection (TRAIN ONLY) ----
            if exp.selector.name == "nirfs" and exp.model.name != "cnn_embed":
                # real perturbation robustness: re-extract TRAIN images under
                # controlled perturbations (train-only, never sees test)
                pert_scores = None
                if exp.selector.use_perturbation:
                    try:
                        from ..features.perturbation import perturbation_robustness_scores
                        from ..splits.writer_split import samples_for
                        train_imgs = samples_for(manifest, split.train)["image_path"].tolist()
                        pert_scores = perturbation_robustness_scores(train_imgs, max_images=30, seed=seed)
                    except Exception as e:  # noqa: BLE001
                        log.warning("perturbation scoring fell back to heuristic: %s", e)
                res = run_nirfs(rel_train, feat_cols, exp.selector,
                                perturbation_scores=pert_scores, seed=seed)
                chosen = res.selected
                selections[task.domain] = {
                    "selected": chosen,
                    "pareto": res.pareto,
                    "selection_frequency": res.selection_frequency,
                }
                write_table(env.reports_dir / f"nirfs_components_{run_id}_{task.domain}".replace(":", "_"),
                            res.component_scores)
            elif exp.selector.name != "none" and exp.model.name != "cnn_embed":
                chosen = get_selector(exp.selector.name)(rel_train, feat_cols, k=exp.selector.subset_size)
                selections[task.domain] = {"selected": chosen}
            else:
                chosen = feat_cols  # none / cnn_embed -> use all

            # ---- fit + calibrate + threshold + score ----
            proba_test, model = fit_predict_proba(model_name, rel_train, rel_test, chosen)

            cal = Calibrator(exp.model.calibration)
            if rel_calib is not None and len(rel_calib) > 5:
                proba_calib, _ = fit_predict_proba(model_name, rel_train, rel_calib, chosen)
                cal.fit(proba_calib, rel_calib["label"].to_numpy())
                proba_test_cal = cal.transform(proba_test)
            else:
                proba_test_cal = proba_test

            # threshold on validation
            thr = 0.5
            if pairs["val"] is not None and len(pairs["val"]) > 5:
                rel_val = (cnn_embedding_pair_features(pairs["val"], path_lookup)
                           if exp.model.name == "cnn_embed"
                           else build_relational_table(pairs["val"], feature_cache, base_names))
                proba_val, _ = fit_predict_proba(model_name, rel_train, rel_val, chosen)
                proba_val = cal.transform(proba_val) if cal._model else proba_val
                thr = pick_threshold(proba_val, rel_val["label"].to_numpy())

            # metrics on test
            labels = rel_test["label"].to_numpy()
            mets = M.all_metrics(labels, proba_test_cal, tuple(exp.fmr_operating_points))
            mets.update(M.calibration_metrics(labels, proba_test_cal))
            # bootstrap CI for EER
            btab = pd.DataFrame({
                "score": proba_test_cal, "label": labels,
                "writer_id_a": rel_test["writer_id_a"].to_numpy(),
            })
            ci = bs.clustered_bootstrap_ci(btab, metric="eer", n_boot=300, seed=seed)
            mets["eer_ci"] = [ci["lo"], ci["hi"]]
            mets["threshold"] = float(thr)
            per_domain[task.domain] = mets

            # save predictions
            pred = rel_test[["pair_id", "label", "writer_id_a", "writer_id_b"]].copy()
            pred["score"] = proba_test_cal
            pred["domain"] = task.domain
            pred["pair_hash"] = pair_manifest_hash(pairs["test"])
            all_predictions.append(pred)

            log.info("[%s] EER=%.3f (CI %.3f-%.3f) AUC=%.3f n_gen=%d n_imp=%d",
                     task.domain, mets["eer"], ci["lo"], ci["hi"], mets["auc"],
                     mets["n_genuine"], mets["n_impostor"])

    agg = M.worst_and_macro(per_domain)

    # ---- persist ----
    if all_predictions:
        preds = pd.concat(all_predictions, ignore_index=True)
        write_table(env.predictions_dir / f"predictions_{run_id}", preds)

    run_manifest = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": exp.to_dict(),
        "config_hash": config_hash,
        "feature_version": FEATURE_VERSION,
        "n_features_base": len(base_names),
        "n_features_relational": len(rel_names),
        "datasets": exp.datasets,
        "audits": audits,
        "protocol": exp.protocol,
        "selector": exp.selector.name,
        "model": exp.model.name,
        "selected_features": selections,
        "per_domain_metrics": per_domain,
        "aggregate": agg,
        "seeds": exp.seeds,
        "runtime_sec": round(time.time() - t0, 2),
        "hardware": {"platform": platform.platform(), "python": platform.python_version()},
        "status": "OK",
    }
    write_json(env.run_manifests_dir / f"{run_id}.json", run_manifest)

    # tables + figures (spec section 12)
    try:
        from ..evaluation.reports import generate_all
        generate_all(env, run_id)
    except Exception as e:  # noqa: BLE001
        log.warning("Report generation skipped: %s", e)

    log.info("DONE %s in %.1fs  worst_domain_EER=%s macro_EER=%s",
             run_id, run_manifest["runtime_sec"],
             agg["worst_domain_eer"], agg["macro_mean_eer"])
    return run_manifest
