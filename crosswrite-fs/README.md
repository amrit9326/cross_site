# CrossWrite-FS

**Nuisance-Invariant Relational Feature Selection for Cross-Dataset Offline Writer Verification**

Given two offline handwriting images, predict whether the **same writer** produced them — with every evaluated writer **unseen during training**. This repository is a faithful, leakage-safe implementation of the specification in
[`../CrossWrite_FS_Codex_Implementation_Plan.md`](../CrossWrite_FS_Codex_Implementation_Plan.md), wired end-to-end and runnable both **locally** (on self-generated synthetic data, no download) and on **Kaggle** (on real handwriting datasets).

- Language: Python 3.10+
- Status (2026-11-28): runs end-to-end; **24/24 tests pass**.
- Research target of the underlying work: *Image and Vision Computing*.

---

## Table of contents
1. [What this does](#1-what-this-does)
2. [How it maps to the plan](#2-how-it-maps-to-the-plan)
3. [Repository layout](#3-repository-layout)
4. [Quick start (local, no download)](#4-quick-start-local-no-download)
5. [Running on Kaggle](#5-running-on-kaggle)
6. [Datasets: what's available & how to attach them](#6-datasets-whats-available--how-to-attach-them)
7. [Configuration reference](#7-configuration-reference)
8. [The CrossWrite pipeline, stage by stage](#8-the-crosswrite-pipeline-stage-by-stage)
9. [Outputs & artifacts](#9-outputs--artifacts)
10. [Testing](#10-testing)
11. [What is implemented vs. deferred](#11-what-is-implemented-vs-deferred)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. What this does

CrossWrite-FS is an **open-set writer verification** system. It:

1. Ingests handwriting datasets into a canonical manifest (one row per image).
2. Audits image quality and excludes unusable samples (PASS gate).
3. Splits **writers** into disjoint partitions *before* any pair is built — the leakage backbone.
4. Extracts an interpretable, multi-level feature bank (**38 base features across 6 families**).
5. Builds **symmetric relational features** for image pairs (**83 relational features**; `verify(A,B) == verify(B,A)`).
6. Selects a compact, nuisance-invariant subset with **NIRFS** (9 components).
7. Trains a classifier (LR / SVM / RF / GBM, or a frozen-CNN embedding baseline), calibrates it, and freezes a decision threshold on validation.
8. Evaluates with biometric metrics (**EER, FNMR@FMR, worst-domain, macro-mean**) and **writer-clustered bootstrap confidence intervals**.
9. Writes a full reproducibility manifest plus auto-generated tables and figures.

The scientific claim it is built to support: *a compact, interpretable relational signature that preserves writer-discriminative information while reducing dependence on dataset/script/condition/quality, improving unseen-domain verification.*

---

## 2. How it maps to the plan

Every numbered stage of the plan is implemented. Pointers:

| Plan stage | Module |
|---|---|
| Stage 1 — adapters & manifest | `src/crosswrite/data/` (`base_adapter.py`, `iam_adapter.py`, `firemaker_adapter.py`, `synthetic_adapter.py`) |
| Stage 2 — audit & PASS gate | `src/crosswrite/audit/audit.py` |
| Stage 3 — writer-first split | `src/crosswrite/splits/writer_split.py` |
| Stage 4 — two-view preprocessing | `src/crosswrite/preprocessing/views.py`, `segmentation/segment.py` |
| Stage 5 — feature bank (6 families) | `src/crosswrite/features/families.py`, `registry.py`, `cache.py` |
| Stage 6 — pair construction | `src/crosswrite/pairing/pairs.py` |
| Stage 7 — relational representation | `src/crosswrite/relational/relational.py` |
| Stage 8 — baselines & selectors | `src/crosswrite/selection/baselines.py`, `models/classifiers.py` |
| Stage 9 — NIRFS (9 components) | `src/crosswrite/selection/nirfs.py`, `features/perturbation.py` |
| Stage 10 — calibration & abstention | `src/crosswrite/calibration/calibrate.py` |
| Stage 11 — explanation | `src/crosswrite/explain/explain.py` |
| §6 protocols (P1–P6) | `src/crosswrite/evaluation/protocols.py` |
| §7 metrics & bootstrap | `src/crosswrite/evaluation/metrics.py`, `bootstrap.py` |
| §9 reproducibility / run manifest | `src/crosswrite/pipelines/run.py`, `hashing.py`, `io_utils.py` |
| §12 tables & figures | `src/crosswrite/evaluation/reports.py` |
| §11 tests | `tests/` |

---

## 3. Repository layout

```
crosswrite-fs/
├── kaggle_entry.py              # THE entrypoint (local + Kaggle)
├── pyproject.toml               # installable package + pinned deps
├── README.md
├── configs/
│   ├── env.yaml                 # LOCAL vs KAGGLE paths + mode flag  (the switch)
│   └── experiments/
│       ├── smoke.yaml           # fast synthetic correctness run
│       ├── core.yaml            # single-dataset run (IAM)
│       └── lodo.yaml            # leave-one-dataset-out (needs >=2 datasets)
├── src/crosswrite/
│   ├── config.py  env.py  hashing.py  io_utils.py  logging_utils.py
│   ├── data/          # dataset adapters + registry
│   ├── audit/         # Stage 2
│   ├── splits/        # Stage 3 (leakage backbone)
│   ├── preprocessing/ segmentation/   # Stage 4
│   ├── features/      # 6 families + registry + cache + perturbation robustness
│   ├── relational/    # Stage 7 symmetric pair features
│   ├── pairing/       # Stage 6
│   ├── selection/     # Stage 8 baselines + Stage 9 NIRFS
│   ├── models/        # classifiers + frozen-CNN embedding
│   ├── calibration/   # Stage 10
│   ├── evaluation/    # metrics, bootstrap, protocols, reports
│   ├── explain/       # Stage 11
│   └── pipelines/run.py   # orchestrator
├── tests/
│   ├── unit/          # feature + metamorphic + additions tests
│   ├── leakage/       # the critical no-leakage guards
│   ├── integration/   # end-to-end + reproducibility
│   └── synthetic/     # known-property image generators
├── data/              # generated/raw (gitignored)
└── artifacts/         # predictions, models, run_manifests, reports (gitignored)
```

---

## 4. Quick start (local, no download)

```bash
cd crosswrite-fs
pip install -e .            # or: pip install -e ".[dev]" for pytest
python kaggle_entry.py      # runs the SMOKE experiment on synthetic data
pytest tests/               # 24 tests
```

The smoke experiment **generates its own synthetic handwriting-like images** (writers with known slant/spacing/texture), so it needs zero external data. Expect `EER ≈ 0.02–0.06, AUC ≈ 0.99` — proof the pipeline learns to discriminate writers.

Override behaviour with environment variables (no file edits needed):

```bash
CW_MODE=local CW_EXP=smoke python kaggle_entry.py      # explicit
CW_EXP=core  python kaggle_entry.py                    # IAM experiment (needs IAM data)
```

| Env var | Meaning | Default |
|---|---|---|
| `CW_MODE` | `local` or `kaggle` | auto-detect |
| `CW_EXP` | experiment name in `configs/experiments/` | `smoke` |
| `CW_IAM_ROOT` | override the IAM path at runtime | from `env.yaml` |

---

## 5. Running on Kaggle

The whole point of `kaggle_entry.py` is that **moving to Kaggle is a config flip, not a code change.**

### Step 1 — set up the notebook
1. Create a new Kaggle Notebook.
2. Upload this folder, or paste `src/` + `kaggle_entry.py` into cells.
3. **Add your dataset(s)** as Notebook inputs (see §6).
4. Enable **GPU** if you plan to run the `cnn_embed` model.

### Step 2 — discover the real input layout (do this first!)
Kaggle mounts datasets under `/kaggle/input/<slug>/`, and the exact folder tree varies by mirror. Run:

```python
import kaggle_entry as k
k.inspect_kaggle_inputs()      # prints the real /kaggle/input/... tree
```

### Step 3 — point the config at the real path
Edit the `kaggle:` block of `configs/env.yaml` (or set `CW_IAM_ROOT`) so the dataset roots match what Step 2 printed. Example:

```yaml
kaggle:
  data_root: /kaggle/working/data
  artifacts_root: /kaggle/working/artifacts
  iam_root: /kaggle/input/iam-handwritten-forms-dataset   # <- match the real slug
  dataset_roots:
    firemaker: /kaggle/input/firemaker
```

Only `/kaggle/working/` is writable — all outputs go there automatically.

### Step 4 — run
```python
import os
os.environ["CW_MODE"] = "kaggle"
os.environ["CW_EXP"]  = "core"      # or "lodo" once >=2 datasets are attached
k.main()
```

Results land in `/kaggle/working/artifacts/` (predictions, run manifest, tables, figures).

---

## 6. Datasets: what's available & how to attach them

The plan specifies **6 research datasets**. Most are **licensed/restricted** and are **not** downloadable without accepting their terms, so this repo ships two working adapters plus a synthetic generator, and the rest are additive.

| Dataset | Adapter | Availability | Notes |
|---|---|---|---|
| **synthetic** | `synthetic_adapter.py` | built-in, no download | correctness/dev; used by `smoke` |
| **IAM** | `iam_adapter.py` | public **Kaggle mirrors** exist | dev stand-in (Latin); not one of the plan's 6 |
| **Firemaker** | `firemaker_adapter.py` | **open** (Zenodo, CC-BY-4.0) | one of the 6; 250 writers × 4 conditions |
| CVL | planned | FKI Bern (gated) / Kaggle mirror | — |
| QUWI | planned | Qatar Univ. request | Arabic+English (cross-script) |
| CERUG-EN | planned | request | — |
| Historical-WI | planned | Zenodo (check license) | strong domain shift |
| BFL | planned | UFPR request | cross-session forensic |

### How a dataset connects to the pipeline (3 things only)
1. **A path** in `configs/env.yaml` under `dataset_roots` (or `iam_root`), per environment.
2. **An adapter** that knows the dataset's folder layout (one file in `src/crosswrite/data/`).
3. **An experiment** that names it: `datasets: [iam, firemaker]`.

> You cannot *run* a real dataset without its bytes on disk — either downloaded locally into `data/raw/<name>/` or attached as a Kaggle input. The adapter + config can exist beforehand; it activates the moment the files appear, with no code change.

### Attaching on Kaggle
- **IAM**: search Kaggle datasets for an IAM forms mirror (e.g. `naderabdelghany/iam-handwritten-forms-dataset`), "Add Input", then set `iam_root` to its `/kaggle/input/...` path.
- **Firemaker**: download `firemaker.tgz` (362 MB) from Zenodo record 1194612, upload it as a Kaggle Dataset, add as input, set `dataset_roots.firemaker`.

### Using locally
Put the extracted dataset under the `local:` path, e.g. `./data/raw/firemaker/300dpi/...`, then `CW_MODE=local CW_EXP=lodo python kaggle_entry.py`.

### ⚠️ IAM / Firemaker layout caveat
The IAM and Firemaker adapters are written against the **documented canonical layouts** (IAM `forms.txt` → writer mapping; Firemaker `300dpi/pN-.../{writer}{cond}.tif`). Kaggle mirrors sometimes nest folders differently. If ingest returns 0 rows or a wrong writer count, run `inspect_kaggle_inputs()`, compare, and adjust **only** the one adapter file + the config path.

---

## 7. Configuration reference

### `configs/env.yaml` — the environment switch
Holds two path blocks (`local:`, `kaggle:`) and a `mode:` flag. Flip `mode` (or set `CW_MODE`) to switch. `dataset_roots` maps any `dataset_id` → its raw root; datasets not listed default to `<data_root>/raw/<id>`.

### `configs/experiments/*.yaml`
| File | Protocol | Datasets | Purpose |
|---|---|---|---|
| `smoke.yaml` | within_dataset | synthetic | fast correctness (no download) |
| `core.yaml` | within_dataset | iam | single-dataset benchmark |
| `lodo.yaml` | lodo | iam + firemaker | **principal** cross-dataset protocol |

Key fields (typed; **unknown keys are rejected**):

```yaml
protocol: within_dataset   # within_dataset | lodo | cross_script | evidence | corruption
datasets: [iam, firemaker]
seeds: [42]
n_outer_folds: 5
max_writers: 80            # cap for bounded runs; null = all
pairing:
  max_genuine_per_writer: 20
  max_impostor_per_writer: 40
  hard_impostor_fraction: 0.5
selector:
  name: nirfs              # nirfs | variance | univariate_auc | l1_lr | mrmr | relieff | boruta | rfe | ga | none
  subset_size: 15          # principal NIRFS subset (Pareto also emits 8/25)
  bootstrap_rounds: 25
  selection_frequency_threshold: 0.6
  # NIRFS component toggles for ablations (all default true):
  use_validity / use_discrimination / use_repeatability / use_nuisance_penalty
  use_perturbation / use_redundancy / use_worst_domain / use_bootstrap_consensus
model:
  name: logreg             # logreg | svm_linear | svm_rbf | rf | gbm | cnn_embed
  calibration: isotonic    # platt | isotonic | none
fmr_operating_points: [0.01, 0.001]
```

**Ablations** (plan §8) are driven by these flags — e.g. set `use_nuisance_penalty: false` to ablate NIRFS component #4, or `selector.name: mrmr` to compare selectors on identical trials.

---

## 8. The CrossWrite pipeline, stage by stage

`pipelines/run.py` executes, per experiment:

```
ingest → audit (PASS gate) → feature cache
  → for each protocol task:
      writer-first split  (train / val / calib / test, all writer-disjoint, hashed)
      → pairs per partition (genuine / random / hard; within-partition only)
      → relational tables (symmetric, order-invariant)
      → feature selection  (NIRFS or baseline — TRAIN ONLY)
      → fit model → calibrate (calib partition) → freeze threshold (val)
      → score test → metrics + writer-clustered bootstrap CI
  → aggregate worst-domain / macro-mean
  → run manifest + predictions + tables + figures
```

**Feature bank (38 base, 6 families):** geometry (8), orientation (5), contour (7), topology (6), texture (7), consistency (5).
**Relational (83):** per-feature `absdiff` + `logratio`, plus vector-level cosine/L2/correlation/histogram-intersection/Jensen-Shannon/Wasserstein/quantile-diff.
**NIRFS (9 components):** validity, discrimination, repeatability, nuisance-leakage penalty, **real** perturbation robustness (re-extracts TRAIN images under blur/JPEG/downscale/contrast/rotate/noise), family-aware redundancy control, worst-domain wrapper, bootstrap consensus, Pareto 8/15/25 subsets.

**Leakage guarantees (enforced + tested):** writers split before pairs; no sample/parent-page crosses partitions; scalers/selectors/calibrators/thresholds fit on train only; test used once; pair-order invariant.

---

## 9. Outputs & artifacts

All under `artifacts/` (local) or `/kaggle/working/artifacts/` (Kaggle):

| Path | Contents |
|---|---|
| `run_manifests/<run_id>.json` | full reproducibility manifest: config, hashes, seeds, selected features, per-domain metrics, calibration (Brier/log-loss/ECE), CIs, runtime, hardware |
| `predictions/predictions_<run_id>.parquet` | per-trial scores + labels + writers + pair hash |
| `reports/results_<run_id>.csv` | per-domain EER (±CI), AUC, FNMR@FMR, Brier, ECE, trial counts |
| `reports/selection_freq_<run_id>.csv` | NIRFS per-feature selection frequency |
| `reports/nirfs_components_<run_id>_*.{parquet,csv}` | per-feature component-score breakdown (auditable) |
| `reports/{det,roc,reliability}_<run_id>.png` | DET / ROC / reliability figures |

Manifests are written atomically (temp-then-rename); nothing final lives only in stdout.

---

## 10. Testing

```bash
pytest tests/            # 24 tests
pytest tests/leakage/    # just the leakage guards
```

Categories:
- **unit / metamorphic** (`tests/unit/`) — feature ranges, declared invariances, all 8 selectors, calibration metrics, distributional relational ops.
- **leakage** (`tests/leakage/`) — writer/sample/parent disjointness, pairs never cross partitions, pair-order invariance, and a **deliberately-leaked split that must trip the detector**.
- **integration** (`tests/integration/`) — tiny synthetic dataset end-to-end; same seed reproduces selected features + metrics.

Synthetic/leakage/metric tests need **no** external data.

---

## 11. What is implemented vs. deferred

**Implemented & verified:** all 11 pipeline stages; 6 feature families; 83 symmetric relational features (incl. JS/Wasserstein/histogram-intersection/quantile); **all 8 selectors** (variance, univariate-AUC, L1-LR, mRMR, ReliefF, Boruta, RFE, GA — no stubs); NIRFS with all 9 components incl. **real** perturbation robustness; LR/SVM/RF/GBM + frozen ResNet18 embedding baseline; Platt/isotonic calibration + frozen thresholds; EER/FNMR@FMR/worst-domain/macro + writer-clustered bootstrap CIs; Brier/log-loss/ECE/reliability; auto tables + figures; full run manifest; IAM + Firemaker + synthetic adapters; P1 within-dataset + P2 LODO.

**Deferred (data-blocked):**
- The 4 remaining real adapters (CVL, QUWI, CERUG-EN, BFL) — licensed, not public.
- Non-degenerate **LODO / cross-script** — needs ≥2 real dataset bytes on disk (Firemaker + IAM gets you there).

**Deferred (runnable, just not yet executed):**
- The 13-item ablation matrix (mechanism exists via config flags) and the full 5-seed final stage.
- Trained-from-scratch Siamese CNN (only the frozen-embedding baseline ships).

All deferred items are additive behind existing interfaces — no rework of the leakage-safe spine.

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| Ingest returns **0 rows** on Kaggle | Wrong path. Run `k.inspect_kaggle_inputs()` and set the real slug in `env.yaml`. |
| Audit status **FAIL** | Dataset has <2 writers with ≥2 samples, or unreadable images; check the printed warnings/errors. |
| `Unknown config keys` error | A typo in a YAML file — config rejects unknown keys on purpose. |
| `LODO ... degenerate` warning | Only one dataset present; attach a second (e.g. Firemaker) to make LODO real. |
| `cnn_embed` very slow / OOM | Enable GPU on Kaggle; or reduce `max_writers`; or use a classical model. |
| sklearn `penalty=l1` FutureWarning | Harmless (sklearn preview). Does not affect results; absent on Kaggle's stable sklearn. |
| `pywt`/`pyarrow` missing locally | `pip install -e .`; on a managed Python use `pip install --user --break-system-packages pywavelets pyarrow`. All present on Kaggle. |

---

*Implementation follows `../CrossWrite_FS_Codex_Implementation_Plan.md`. The verification output is algorithmic similarity evidence only — not a claim of authorship, personality, physical pen pressure, or forensic certainty.*
