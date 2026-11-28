# CrossWrite-FS: Complete Codex Implementation Plan

**Working title:** *CrossWrite-FS: Nuisance-Invariant Relational Feature Selection for Cross-Dataset Writer Verification*  
**Primary task:** Offline, open-set writer verification  
**Primary target:** *Image and Vision Computing*  
**Implementation language:** Python 3.11+  
**Purpose of this document:** This is the master specification that Codex must follow to build, test, evaluate, and package the complete research pipeline.

---

## 1. Research objective and non-negotiable scope

Build a system that receives two offline handwriting images and predicts whether they were produced by the same writer. Every evaluated writer must be unseen during model training.

The main research contribution is **NIRFS**, a nuisance-invariant, stability-aware feature-selection method. NIRFS must retain relational handwriting features that distinguish writers while penalizing features that mainly encode dataset, script, language, scanner, resolution, content, or image quality.

The paper must not be implemented or described as merely “50 handcrafted features plus a classifier.” It must demonstrate four linked contributions:

1. Multilevel, interpretable handwriting representation.
2. Verification-specific relational comparison of two samples.
3. Nuisance-aware and stability-aware feature selection.
4. Generalization to unseen writers and an entirely unseen dataset.

### Out of scope

- Closed-set writer identification as the principal task.
- Random image-, line-, patch-, or pair-level train/test splitting.
- Using test data to choose features, tune models, calibrate scores, select thresholds, or mine hard negatives.
- Claiming physical pen pressure from offline pixel intensity.
- Treating samples from different datasets as genuine pairs.
- Using cross-dataset impostor pairs for the main experiment; these are usually trivial because the model can detect the dataset instead of the writer.

---

## 2. Exact system input and output

### 2.1 Research-pipeline input

The pipeline accepts one or more dataset roots plus a dataset-specific YAML configuration. Every source image must be converted to a canonical manifest row.

Required fields:

| Field | Type | Rule |
|---|---:|---|
| `dataset_id` | string | Stable dataset identifier |
| `sample_id` | string | Globally unique image/document identifier |
| `writer_id_local` | string | Writer label supplied by the dataset |
| `writer_id_global` | string | `dataset_id::writer_id_local`; never merge identities across datasets without proof |
| `image_path` | string | Resolved path to the source image |
| `source_level` | enum | `page`, `paragraph`, `line`, `word`, or `unknown` |
| `script` | string/null | Latin, Arabic, Chinese, etc. |
| `language` | string/null | Language, if documented |
| `session_id` | string/null | Acquisition session, if documented |
| `text_id` | string/null | Copied text/content identity, if documented |
| `condition` | string/null | Natural, uppercase, disguised, free text, mobile, historical, etc. |
| `dpi` | float/null | Must remain unknown rather than guessed |
| `license_status` | enum | `approved`, `restricted`, or `unknown` |
| `file_hash` | string | SHA-256 of original bytes |

Optional metadata must remain null when unavailable. Codex must never fabricate script, session, text, device, or DPI labels.

### 2.2 Inference input

```python
verify(image_a, image_b, evidence_level="auto")
```

Supported formats: PNG, JPEG, TIFF, BMP, and losslessly decoded PDF pages if permitted by the dataset. Both inputs may be page, paragraph, line, or word images, but they should contain comparable amounts of handwriting. The quality module must flag severe evidence mismatch.

### 2.3 Inference output

```json
{
  "same_writer_probability": 0.91,
  "decision": "same_writer",
  "threshold": 0.63,
  "quality_status": "valid",
  "uncertainty": 0.08,
  "evidence_level": "page",
  "supporting_families": ["orientation", "curvature", "texture"],
  "opposing_families": ["layout"],
  "warnings": []
}
```

The binary decision is optional when quality is invalid or evidence is insufficient. In that case the system must abstain rather than return false certainty.

### 2.4 Research outputs

The completed pipeline must produce:

- validated sample, split, and pair manifests;
- dataset audit reports and visual quality-control sheets;
- versioned sample-level and pair-level feature caches;
- trained models, calibrators, thresholds, and NIRFS selections;
- trial-level prediction files for every experiment;
- per-dataset, macro-average, and worst-domain metrics;
- confidence intervals and paired statistical comparisons;
- publication-ready tables and figures;
- a reproducibility report containing hashes, configuration, seed, runtime, and environment;
- a simple inference API and CLI.

---

## 3. Datasets and admission gates

Start with the following six datasets, but admit a dataset only after its adapter and audit pass. Do not force an unsuitable dataset into the study.

| Dataset | Intended role | Required audit |
|---|---|---|
| BFL | Cross-session forensic verification | Confirm 315 writers, three sessions/samples, labels, and usable scans |
| Firemaker | Cross-condition robustness | Confirm four pages/conditions per writer: natural, uppercase, disguised, and free text |
| CVL | Cross-language/content variation | Confirm writer mapping, English/German metadata, and number of samples per writer |
| QUWI | Arabic-English cross-script verification | Confirm that Arabic and English pages map to the same writer identities |
| CERUG-EN | Limited-text and English paragraph/word evidence | Confirm writer labels and reconstructable page/paragraph relationships |
| Historical-WI | Strong historical-domain shift | Confirm at least two usable pages per evaluated writer and legal use of released labels |

BFL officially reports 315 writers with three samples collected in separate sessions; Firemaker reports 250 writers under four controlled writing conditions; QUWI reports Arabic and English writing from 1,017 volunteers; and Historical-WI reports 3,600 pages from 720 writers. These properties make them useful for session, condition, script, and historical-domain tests respectively [R1–R4].

### Dataset admission criteria

A dataset is eligible only if:

- its research use and required citation are documented;
- writer identities can be mapped unambiguously;
- at least two independent samples exist for every writer used in genuine trials;
- the original page/document relationship can be retained for all derived lines and patches;
- duplicate and near-duplicate contamination can be measured;
- sufficient genuine and impostor trials can be generated without crossing partitions;
- no official test labels or evaluation restrictions are violated.

Writers with one usable sample may contribute to neither genuine verification nor the primary benchmark. Retain them in an exclusion report. Add IAM, a smartphone corpus, KHATT, or CASIA only after the six-dataset pipeline is stable and the new adapter passes the same gates.

---

## 4. Repository and configuration design

```text
crosswrite-fs/
├── README.md
├── pyproject.toml
├── uv.lock                         # or another committed lock file
├── configs/
│   ├── datasets/                   # one YAML per dataset
│   ├── features/                   # feature registry and variants
│   ├── selectors/                  # NIRFS and baseline selectors
│   ├── models/                     # model/search spaces
│   └── experiments/                # frozen protocol configs
├── data/
│   ├── raw/                        # immutable; gitignored
│   ├── manifests/
│   ├── processed/
│   ├── pairs/
│   └── cache/
├── src/crosswrite/
│   ├── data/                       # base adapter + dataset adapters
│   ├── audit/
│   ├── preprocessing/
│   ├── segmentation/
│   ├── features/
│   ├── relational/
│   ├── pairing/
│   ├── selection/
│   ├── models/
│   ├── calibration/
│   ├── evaluation/
│   ├── explainability/
│   └── pipelines/
├── tests/
│   ├── unit/
│   ├── synthetic/
│   ├── leakage/
│   ├── integration/
│   └── regression/
├── scripts/
├── reports/
│   ├── audits/
│   ├── tables/
│   └── figures/
└── artifacts/
    ├── predictions/
    ├── models/
    └── run_manifests/
```

Use typed configuration models. Reject unknown configuration keys. Production experiments must run from CLI/configuration, not depend on notebooks.

Suggested commands:

```bash
crosswrite ingest --dataset bfl
crosswrite audit --dataset bfl
crosswrite split --protocol within_dataset --seed 42
crosswrite preprocess --dataset bfl
crosswrite extract --dataset bfl
crosswrite pairs --protocol within_dataset --seed 42
crosswrite train --config configs/experiments/core.yaml
crosswrite evaluate --run-id RUN_ID
crosswrite report --run-id RUN_ID
crosswrite verify IMAGE_A IMAGE_B --model ARTIFACT
```

---

## 5. End-to-end framework Codex must implement

### Stage 1 — Dataset adapters and immutable manifest

Define a `DatasetAdapter` interface with `discover()`, `parse_identity()`, `parse_metadata()`, `validate()`, and `build_manifest()`.

For every raw file, produce exactly one of:

- one valid manifest row; or
- one exclusion record containing a machine-readable reason.

Never rename or modify raw data. Namespace writer IDs by dataset. Store manifests as Parquet plus a human-readable CSV sample.

### Stage 2 — Dataset and image audit

Audit:

- unreadable, truncated, encrypted, or unsupported files;
- blank pages and insufficient foreground ink;
- RGB, grayscale, alpha-channel, palette, 8/16-bit, and inverted images;
- extreme dimensions, decompression bombs, and excessive memory requirements;
- exact duplicates using SHA-256;
- near-duplicates using perceptual hashes and registration-aware similarity;
- contradictory writer/session/content labels;
- filename collisions and case sensitivity;
- writers with fewer than two independent samples;
- printed templates, ruling lines, stamps, and scanner borders;
- foreground density, skew, resolution, and dimensions by dataset.

Near-duplicates must be reviewed. If two samples are derived from the same scan, they must never occur on opposite sides of a split or as a genuine trial pretending to represent independent evidence.

**Gate:** No later stage runs until the audit report states `PASS`, `PASS_WITH_DOCUMENTED_WARNINGS`, or excludes the dataset.

### Stage 3 — Writer-first protocol declaration

Split **writer identities before generating pairs, lines, patches, normalization parameters, hard negatives, or feature selections**.

Correct order:

```text
raw samples → writer partition → samples inside partition → derived regions → pairs
```

All samples, pages, lines, words, and patches belonging to a writer must remain in one partition. The test writer set is immutable after it is created. Purely deterministic image decoding may be cached before the split, but no fitted preprocessing or data-derived parameter may use validation/test samples.

### Stage 4 — Two-view preprocessing

Generate two deterministic views from each accepted image:

1. **Geometry-preserving view:** mild illumination correction, border removal, conservative deskew, and foreground mask. Use for margins, layout, line geometry, and global slant.
2. **Style-normalized view:** foreground crop, controlled scale normalization, binarization, contour, skeleton, lines, and patches. Use for local shape, topology, texture, and multiscale descriptors.

Store preprocessing parameters and quality flags. Fit any data-dependent parameter on training data only. Do not normalize each entire dataset using test-set statistics.

If line segmentation fails, keep page-compatible features and mark line-dependent features missing. If evidence is too small, return an insufficient-evidence flag. Never silently replace a failed feature with zero.

### Stage 5 — Interpretable sample-level feature bank

Implement six registered families:

1. Page/line geometry: ink density, occupancy, margin asymmetry, line count, spacing, baseline drift.
2. Slant/orientation: dominant orientation, circular dispersion, entropy, anisotropy, local slant variability, cross-scale agreement.
3. Contour/stroke shape: curvature summaries, direction transitions, stroke-width proxy, boundary roughness, solidity.
4. Topology/connectivity: components, area distribution, skeleton endpoints, junctions, holes, branch length, eccentricity.
5. Texture/frequency/fractal: LBP, LPQ, Gabor, wavelet energy, multiscale entropy, fractal dimension, lacunarity, autocorrelation.
6. Local consistency/robustness: patch and line dispersion, prototype concentration, resolution/binarization/rotation stability, foreground intensity proxy.

Each registered feature must declare:

- name, family, version, definition, and valid evidence levels;
- expected numeric range and dtype;
- required preprocessing view;
- missing-value policy;
- expected transformation behavior;
- computational cost;
- unit and synthetic tests.

Where meaningful, retain robust distributions over patches/lines using median, IQR, 10th/90th percentiles, robust deviation, and histogram—not only a page mean.

### Stage 6 — Pair construction

Generate pairs separately inside train, validation, and test partitions.

- **Genuine:** different independent samples from the same writer.
- **Random impostor:** samples from different writers within the same dataset.
- **Hard impostor:** different writers matched on dataset, script, content type, evidence amount, and image quality, then optionally ranked by training-only similarity.

Rules:

- Prefer genuine trials across session, content, script, or condition when metadata permits.
- Do not pair an image with itself.
- Do not use two crops from the same parent page as independent genuine evidence.
- Unordered pair `(A,B)` equals `(B,A)`; deduplicate using canonical ordering.
- Cap trials per writer so prolific writers do not dominate.
- Fix and hash all pair manifests. Every competing method must use identical test trials.
- Generate large impostor sets in streaming/chunked form to prevent quadratic memory growth.

Pair manifest fields must include pair ID, both sample IDs, both writer IDs, parent page IDs, label, dataset, scripts, sessions, content IDs, conditions, evidence level, negative type, split, fold, and seed.

### Stage 7 — Relational representation

Transform two sample representations into symmetric pair features:

- standardized absolute difference;
- symmetric log-ratio where mathematically valid;
- cosine/correlation distance for vectors;
- histogram intersection and Jensen-Shannon distance;
- Wasserstein distance for ordered distributions;
- quantile differences;
- cross-level agreement;
- nearest-patch and line-distribution consistency.

Swapping image A and image B must produce identical relational features within numerical tolerance. All scalers, imputation values, histogram bins, and reference distributions are fitted on training writers only.

### Stage 8 — Baseline representations and selectors

Before NIRFS, implement reproducible baselines:

- Full proposed relational bank without selection.
- HOG, LBP, LPQ, Gabor, and wavelet descriptors.
- A pretrained visual embedding with frozen weights plus cosine/difference representation.
- Siamese CNN or a published writer-embedding baseline if compute and licensing permit.
- Feature selectors: variance filter, univariate AUC/MI, mRMR, ReliefF, L1 logistic regression, RFE, Boruta, conventional stability selection, and one evolutionary selector such as GA.
- Classifiers: regularized logistic regression, linear/RBF SVM, random forest, XGBoost/LightGBM, and shallow MLP.

The principal comparison must match training data, pair manifests, tuning budget, and evaluation protocol. Record failures rather than deleting weak baseline runs.

### Stage 9 — NIRFS

Implement NIRFS as composable modules, all switchable for ablation:

1. **Validity:** remove non-finite, highly missing, constant, and extraction-unstable features.
2. **Discrimination:** quantify genuine/impostor separation on training/inner-validation data.
3. **Repeatability:** reward low genuine-pair variation across sessions, content, scripts, and conditions.
4. **Nuisance leakage:** penalize features that make dataset, script, resolution bin, acquisition condition, or content easy to predict without improving held-out-domain verification.
5. **Perturbation robustness:** measure sensitivity to controlled blur, JPEG compression, downsampling, contrast change, noise, and small rotation.
6. **Redundancy:** cluster correlated features and apply family-aware redundancy control.
7. **Worst-domain wrapper:** optimize the weakest source-domain validation score, not only the pooled mean.
8. **Bootstrap consensus:** repeat selection on writer-clustered resamples and retain features meeting a predeclared selection-frequency threshold.
9. **Pareto output:** produce fixed 8-, 15-, and 25-feature subsets; use 15 as the principal subset unless training-only validation selects another predeclared size.

Weights, subset sizes, and stability thresholds must be chosen inside inner validation and then frozen. NIRFS may not access the outer test dataset. Save component scores and selection frequencies so every selected feature is auditable.

### Stage 10 — Model fitting, calibration, and abstention

Fit model hyperparameters using inner validation only. If class weights are required, calculate them from training pairs. Calibrate probabilities using a writer-disjoint calibration partition with Platt scaling or isotonic regression; select the method through training-only validation. Calibration is important because classifier confidence can be systematically miscalibrated [R8].

Choose deployment thresholds on validation data for declared operating points. Freeze the threshold before test evaluation. Define abstention rules using training/validation quality distributions, never test failures.

### Stage 11 — Explanation

Return family-level and feature-level evidence. For linear models use signed standardized contributions; for tree models use SHAP computed only after the model is frozen. Explanations must map to meaningful properties such as orientation or curvature, not anonymous feature indices.

Do not claim causal authorship, personality, physical pressure, or forensic certainty. State that the output is algorithmic similarity evidence.

---

## 6. Leakage-safe evaluation design

Ordinary stratified K-fold is insufficient because the same writer can appear in multiple folds. Group-aware splitting keeps groups non-overlapping [R6], but pair data involve two writer identities; therefore, Codex must split the writer roster first and only then create pairs.

### Protocol P1 — Within-dataset open-set verification

- Outer loop: five writer-disjoint folds per dataset, repeated with three predefined seeds if writer counts permit.
- Inner loop: three writer-disjoint folds on the outer-training writers for feature selection and hyperparameter tuning.
- Calibration: a writer-disjoint subset of outer-training writers or cross-fitted inner predictions.
- Test: outer fold used once after all choices are frozen.
- Report per-fold trial counts and writer counts.

If a dataset is too small to sustain five folds with both genuine and impostor trials, reduce the number of folds and document it; never create invalid folds merely to keep `k=5`.

### Protocol P2 — Leave-one-dataset-out (principal protocol)

For each eligible dataset `D`:

1. Hold out all of `D` as the external test domain.
2. Use only the remaining datasets for preprocessing fitting, relational scaling, NIRFS, model selection, calibration, and threshold selection.
3. Tune using inner leave-one-source-dataset-out validation, with writer-disjoint folds inside a source if necessary.
4. Freeze the full pipeline.
5. Evaluate once on within-dataset trials from `D`.

Never build main impostor trials by pairing a source-dataset sample with a held-out-dataset sample. This would reward dataset recognition.

### Protocol P3 — Cross-script

Use datasets with verified same-writer cross-script samples, principally QUWI. Test Arabic-to-English and English-to-Arabic enrolment/query directions separately, plus their pooled symmetric result. Script labels may define the trial protocol but may not leak as inference inputs.

### Protocol P4 — Cross-condition/session

Use BFL sessions and Firemaker conditions. Report natural-to-natural, natural-to-uppercase, natural-to-disguised, and natural-to-free-text separately where available.

### Protocol P5 — Evidence sufficiency

Evaluate word, three-word, line, three-line, half-page, and full-page evidence only when those units can be produced without test-dependent selection. Use deterministic crops/segments and keep every derivative attached to its parent document. Prior writer-verification work has explicitly studied performance as a function of handwritten text amount [R9].

### Protocol P6 — Corruption robustness

Generate deterministic perturbations at fixed severities: blur, JPEG compression, downsampling, contrast change, small rotations, and background noise. Evaluate clean-clean and clean-corrupted pairs. Do not tune perturbation strength on test performance.

---

## 7. Metrics: what to calculate and how to report it

Biometric evaluation should emphasize false-match and false-non-match trade-offs rather than ordinary accuracy. ISO/IEC 19795-1 establishes biometric performance-testing principles, error metrics, and reporting requirements; NIST likewise describes DET analysis as the trade-off between false matches and false non-matches [R5, R7].

### Primary metrics

| Metric | Meaning | Reporting rule |
|---|---|---|
| EER | Point where FMR and FNMR are equal | Lower is better; interpolate consistently and report 95% clustered-bootstrap CI |
| FNMR at FMR = 1% | Genuine rejection at a security-constrained false-match rate | Report from the score curve and at a validation-fixed threshold |
| FNMR at FMR = 0.1% | Stricter operating point | Report only when the impostor trial count is sufficient; otherwise mark `not estimable` |
| ROC-AUC | Threshold-independent genuine/impostor ranking | Higher is better; never use alone |
| Worst-domain EER | Maximum EER across held-out datasets | Principal robustness measure |
| Macro mean EER | Equal-weight mean across datasets | Do not pool all pairs and let large datasets dominate |

Use `FMR` and `FNMR` in the manuscript; `FAR` and `FRR` may be given as familiar aliases. `TAR at FAR=x` is equivalent to `1 - FNMR at FMR=x` and may be included for comparison with prior papers.

At least 10,000 valid impostor trials are desirable before reporting the 0.1% operating region. Always show the actual number of genuine and impostor trials and a confidence interval; do not print unsupported extra decimal places.

### Calibration and decision metrics

- Brier score.
- Log loss.
- Expected calibration error with binning fully specified.
- Reliability diagram.
- Actual test FMR and FNMR at the threshold selected on validation.
- Coverage-risk curve when abstention is enabled.

### Efficiency and compactness

- number of selected base and relational features;
- feature extraction time per page and per pair;
- inference latency and throughput;
- peak CPU RAM and GPU memory;
- model/artifact size;
- preprocessing failure and abstention rates.

Measure latency after warm-up, state hardware and batch size, and report median plus 95th percentile.

### Statistical uncertainty and comparison

- Use paired, writer-clustered bootstrap resampling so all trials involving a sampled writer move together.
- Produce 95% confidence intervals for EER, AUC, and operating-point error rates.
- Compare NIRFS with each baseline using paired bootstrap differences on identical test trials.
- Use Holm correction for multiple planned comparisons.
- Summarize ranks across datasets with Friedman plus corrected post-hoc testing only when the number of datasets/methods supports it.
- DeLong’s test is a standard nonparametric comparison for correlated ROC AUCs [R10], but ordinary DeLong assumptions do not address the dependence created when many handwriting pairs share writers. Therefore, clustered bootstrap is the primary inference method here.
- Do not treat folds as independent observations or use the standard deviation across folds as the only uncertainty estimate; cross-validation uncertainty can be substantial, especially with smaller samples [R11].

### Metrics that must not be primary

- Raw accuracy: threshold- and prevalence-dependent.
- F1: useful only as a secondary descriptive metric at a validation-fixed threshold.
- Pair-weighted pooled performance: can hide failure on small datasets.
- minDCF: include only if the paper declares application-specific target priors and error costs before testing.

---

## 8. Required experiment matrix

Run experiments in this order:

### Smoke stage

- BFL and Firemaker only.
- One seed, logistic regression, SVM, full relational bank, one standard selector, NIRFS.
- Purpose: validate correctness and runtime—not paper claims.

### Core stage

- All six admitted datasets.
- Within-dataset and leave-one-dataset-out protocols.
- Logistic regression, SVM, random forest, and gradient boosting.
- Three seeds.
- All principal feature-selection baselines.

### Final stage

- Frozen configuration and pair manifests.
- Five seeds when computationally feasible.
- All primary protocols, confidence intervals, calibration, runtime, and error analysis.
- No configuration change after inspecting external-test results. Any necessary correction creates a new version and reruns all affected methods.

### Mandatory ablations

1. Full bank versus 8/15/25-feature NIRFS subsets.
2. Remove relational transformations.
3. Remove repeatability scoring.
4. Remove nuisance-leakage penalty.
5. Remove perturbation robustness.
6. Remove redundancy control.
7. Replace worst-domain objective with mean-domain objective.
8. Remove bootstrap consensus.
9. Random versus hard impostors.
10. Remove each feature family.
11. Page versus line versus limited-text evidence.
12. Handcrafted, learned, and hybrid representations.
13. Train-selector model transfer: select with LR/SVM, freeze features, evaluate with an unseen model family.

---

## 9. Engineering optimization and reproducibility

- Cache sample-level features once; never recompute them for every pair.
- Key caches by raw image hash, preprocessing version, extractor version, and configuration hash.
- Store scalar tables as Parquet and large arrays in chunked Zarr/HDF5 or compressed NumPy files.
- Vectorize relational feature construction and stream large pair sets.
- Use bounded worker pools; OpenCV/PyTorch thread counts must be controlled to avoid oversubscription.
- Fix Python, NumPy, scikit-learn, and PyTorch seeds. Record nondeterministic GPU operations.
- Use float32 for cached descriptors where numerically safe; use float64 for ROC thresholding and statistical calculations.
- Make every stage resumable and atomic: write temporary artifact, validate, then rename to final.
- Record code commit, environment lock hash, dataset manifest hash, split hash, pair hash, feature hash, config hash, seed, hardware, and runtime.
- Never store a final result only in terminal output.

Every run manifest must contain:

```text
run_id, timestamp, git_commit, environment_hash, config_hash,
dataset_versions, sample_manifest_hash, split_manifest_hash,
pair_manifest_hash, preprocessing_version, feature_version,
selector, selected_features, model, hyperparameters, calibrator,
threshold_policy, seeds, metrics, confidence_intervals,
runtime, hardware, warnings, status
```

---

## 10. Edge conditions Codex must handle explicitly

| Condition | Required behavior |
|---|---|
| Corrupt/unreadable image | Exclude with reason; pipeline continues |
| Blank or near-blank image | Mark invalid; never impute handwriting features |
| Unknown/inconsistent DPI | Preserve null; use dimensionless normalized features where possible |
| Extreme image size | Safe decode limit and tiled processing or exclusion |
| Alpha/inverted/16-bit image | Deterministic conversion with audit record |
| Duplicate across writer labels | Critical audit failure pending review |
| Multiple crops from one page | Inherit parent ID; remain within the same partition |
| One sample per writer | Exclude from genuine verification |
| Missing script/session/content | Keep null; omit only the protocol requiring that metadata |
| Segmentation failure | Use compatible page features, set missing flags, possibly abstain |
| No foreground after preprocessing | Invalid sample; no prediction |
| Constant/all-missing feature | Remove inside training; log removal |
| NaN/Inf feature | Defined missing policy fitted on training; no silent zero fill |
| Pair order reversed | Identical relational vector and prediction |
| Pair explosion | Deterministic per-writer caps and streaming generation |
| Too few positives/negatives in fold | Reject/rebuild split; do not train single-class folds |
| Strong class imbalance | Train weights from training only; report prevalence-independent biometric metrics |
| Too few impostors for FMR 0.1% | Mark metric not estimable |
| Score ties around EER | Use documented interpolation and regression tests |
| New unseen dataset metadata | Inference must work without dataset/script labels |
| Unsupported evidence mismatch | Warn or abstain; do not return unjustified confidence |
| Restricted dataset license | Keep data local and exclude raw images from release |
| Interrupted run | Resume from validated cache without mixing versions |

---

## 11. Testing requirements

### Unit and synthetic tests

Create synthetic images with known line spacing, slant, stroke width, circles/holes, branches, texture, density, and curvature. Assert monotonic or known responses. Test empty images, one-pixel strokes, border-touching ink, noise-only pages, and degenerate contours.

### Metamorphic tests

For each feature, declare whether translation, scale, small rotation, contrast, compression, and resolution should leave it invariant, mildly change it, or strongly change it. Tests must verify the declared behavior within tolerance.

### Leakage tests

Automatically assert:

- disjoint writer sets across train/validation/test;
- disjoint sample and parent-document IDs;
- no pair crosses partitions;
- no test-fitted scaler, imputer, selector, calibrator, threshold, or hard-negative index;
- held-out dataset absent from every fitted artifact in leave-one-dataset-out runs;
- identical test-pair hashes for all compared methods.

### Integration and regression tests

- Run a tiny synthetic dataset end to end.
- Re-running with the same seed must reproduce manifests, selected features, and metrics within tolerance.
- Pair reversal must not alter predictions.
- Cached and uncached feature extraction must agree.
- A deliberately leaked toy dataset should trigger the leakage detector.
- Metric implementations must match trusted toy examples and handle ties/single-class errors deliberately.

### Visual quality control

For at least 20 stratified samples per dataset, generate contact sheets showing original image, foreground mask, crop, lines, patches, contour, skeleton endpoints/junctions, orientation histogram, and quality flags. A researcher must sign off before core experiments.

---

## 12. Automated tables and figures

Generate directly from saved predictions and run manifests:

1. Dataset/admission summary.
2. Within-dataset open-set results.
3. Leave-one-dataset-out macro and worst-domain results.
4. Cross-script and cross-condition results.
5. NIRFS versus feature-selector baselines.
6. Feature-family and NIRFS-component ablations.
7. Feature count versus EER.
8. Per-feature selection frequency and nuisance leakage.
9. DET and ROC curves with uncertainty bands.
10. Reliability diagram and Brier/ECE table.
11. Evidence-amount curve.
12. Corruption-severity robustness curve.
13. Runtime, memory, and artifact-size table.
14. Failure/abstention and qualitative error analysis.

Every table must state dataset, protocol, writer count, genuine trial count, impostor trial count, seeds, aggregation method, and confidence interval.

---

## 13. Step-by-step build plan and acceptance gates

### Phase 0 — Scaffold and reproducibility

Create package, schemas, logging, CLI, configuration validation, lock file, run manifests, and tests.

**Done when:** clean install succeeds; lint/type/unit tests pass; a run receives a unique reproducible ID.

### Phase 1 — Ingest and audit BFL + Firemaker

Build adapters and audit reports. Resolve duplicates and writer/session/condition mappings.

**Done when:** every discovered file has a valid manifest or explicit exclusion; sample counts reconcile with source documentation or differences are explained.

### Phase 2 — Preprocessing and visual QA

Implement two-view preprocessing, segmentation, quality flags, and contact sheets.

**Done when:** synthetic tests pass and manual review approves at least 20 stratified samples per dataset.

### Phase 3 — Feature registry and cache

Implement the six families incrementally with definitions and tests.

**Done when:** every enabled feature has range/missingness/metamorphic tests; cached and uncached output match.

### Phase 4 — Splits, pairs, and relational features

Implement writer-first partitions, fixed pair manifests, hard/random negatives, symmetric relational operators, and streaming.

**Done when:** all leakage assertions pass and pair reversal is invariant.

### Phase 5 — Metrics and conventional baselines

Implement ROC/DET, EER, operating points, calibration, confidence intervals, baseline models, and selectors.

**Done when:** metrics pass toy/regression tests and one BFL/Firemaker smoke experiment completes reproducibly.

### Phase 6 — NIRFS

Implement each scoring component, consensus selection, Pareto subsets, audit output, and configuration-controlled ablations.

**Done when:** NIRFS never reads outer-test artifacts; repeated identical runs return the same selection; component ablations execute without code edits.

### Phase 7 — Remaining dataset adapters

Add CVL, QUWI, CERUG-EN, and Historical-WI one at a time.

**Done when:** every admitted dataset independently passes audit, visual QA, pair capacity, and leakage tests.

### Phase 8 — Core experiments

Run all admitted datasets, principal baselines, three seeds, within-dataset and leave-one-dataset-out protocols.

**Done when:** all methods share test manifests; no test tuning occurs; prediction files and run manifests are complete.

### Phase 9 — Freeze and final experiments

Freeze protocol/configuration hashes, run final seeds and ablations, compute clustered confidence intervals, and generate outputs.

**Done when:** the complete results package can be regenerated from commands in the README without manual table editing.

### Phase 10 — Inference and release package

Export the best frozen model, selector, preprocessing versions, calibrator, threshold policy, feature definitions, licensing notes, and verification CLI/API.

**Done when:** two new images can be processed end to end; invalid inputs trigger warnings/abstention; model-card limitations are documented.

---

## 14. Final scientific completion checklist

The work is ready for manuscript writing only when all answers are **yes**:

- Are all test writers unseen during training and selection?
- Was every split made before pair/patch construction?
- Is the external dataset untouched until the final LODO evaluation?
- Were all preprocessing statistics, imputers, scalers, selectors, calibrators, and thresholds fitted without test data?
- Are test pair manifests identical across compared methods?
- Are results reported per dataset, macro-averaged, and by worst domain?
- Are EER, FNMR at fixed FMR, ROC-AUC, calibration, efficiency, and abstention reported appropriately?
- Are low-FMR claims supported by enough impostor trials and confidence intervals?
- Are statistical intervals clustered by writer rather than pretending pairs are independent?
- Does NIRFS beat or materially improve robustness over standard selectors, particularly on worst-domain EER?
- Does the compact subset remain useful across multiple classifier families?
- Are all feature definitions, failures, exclusions, seeds, hashes, and runtime artifacts preserved?
- Can a fresh environment reproduce the main tables and figures automatically?

If the answer to any leakage question is no, the affected experiment is invalid and must be rerun.

---

## 15. Expected final claim

The intended evidence-backed claim is:

> CrossWrite-FS learns a compact and interpretable relational handwriting signature that preserves writer-discriminative information while reducing dependence on dataset, script, content, acquisition condition, and image quality, thereby improving open-set and unseen-domain writer verification.

The project is still scientifically useful if it does not beat every deep model within every source dataset. The stronger and more defensible success condition is competitive average performance with better worst-domain generalization, lower nuisance leakage, greater interpretability, and substantially fewer features.

---

## References

- **[R1]** Brazilian Forensic Letter Database. Official dataset page: https://web.inf.ufpr.br/vri/databases/brazilian-forensic-letter-database/
- **[R2]** Firemaker image collection for benchmarking forensic writer identification. Zenodo: https://zenodo.org/records/1194612
- **[R3]** Al-Maadeed, S. et al. *QUWI: An Arabic and English Handwriting Dataset for Offline Writer Identification*. IEEE: https://ieeexplore.ieee.org/document/6424486/
- **[R4]** Fiel, S. et al. *ICDAR2017 Competition on Historical Document Writer Identification (Historical-WI)*. Dataset: https://zenodo.org/records/1324999
- **[R5]** ISO/IEC 19795-1:2021. *Biometric performance testing and reporting—Principles and framework*: https://www.iso.org/standard/73515.html
- **[R6]** scikit-learn. *StratifiedGroupKFold* documentation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- **[R7]** NIST. *A Tale of Two Errors: Measuring Biometric Algorithms*: https://www.nist.gov/blogs/taking-measure/tale-two-errors-measuring-biometric-algorithms
- **[R8]** Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML/PMLR: https://proceedings.mlr.press/v70/guo17a.html
- **[R9]** Brink, A. et al. *How Much Handwritten Text Is Needed for Text-Independent Writer Verification and Identification?*: https://www.ai.rug.nl/~mbulacu/brink_textamount.pdf
- **[R10]** DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). *Comparing the Areas Under Two or More Correlated ROC Curves: A Nonparametric Approach*: https://pubmed.ncbi.nlm.nih.gov/3203132/
- **[R11]** Varoquaux, G. (2018). *Cross-validation failure: Small sample sizes lead to large error bars*. NeuroImage: https://pubmed.ncbi.nlm.nih.gov/28655633/
