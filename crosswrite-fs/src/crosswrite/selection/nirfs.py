"""NIRFS -- Nuisance-Invariant Relational Feature Selection (spec Stage 9).

Composable scoring modules, each switchable for ablation. The final per-feature
score combines the enabled components; features are then chosen with family-aware
redundancy control and a bootstrap-consensus frequency threshold. Pareto subset
sizes (8/15/25) are produced; the principal subset is 15.

STRICT RULE: NIRFS only ever sees TRAIN (+ inner-validation) pairs and the
source-domain labels needed for the nuisance penalty. It NEVER reads the outer
test domain. All component scores + selection frequencies are returned so every
selected feature is auditable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..config import SelectorConfig
from ..logging_utils import get_logger

log = get_logger()


@dataclass
class NIRFSResult:
    selected: list[str]                   # principal subset (size = subset_size)
    pareto: dict[int, list[str]]          # {8: [...], 15: [...], 25: [...]}
    component_scores: pd.DataFrame        # per-feature component breakdown
    selection_frequency: dict[str, float]
    combined_score: dict[str, float]


def _impute(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(X))
    X = X.copy()
    X[inds] = np.take(med, inds[1])
    return X, med


# --------------------------- component scores ------------------------------ #
def _validity(X) -> np.ndarray:
    """1.0 if feature is usable (finite, non-constant, not mostly-missing)."""
    frac_missing = np.mean(~np.isfinite(X), axis=0)
    var = np.nanvar(X, axis=0)
    ok = (frac_missing < 0.4) & (var > 1e-12)
    return ok.astype(float)


def _discrimination(X, y) -> np.ndarray:
    """|AUC-0.5|*2 per feature on genuine/impostor labels."""
    s = np.zeros(X.shape[1])
    if y.min() == y.max():
        return s
    for j in range(X.shape[1]):
        try:
            s[j] = abs(roc_auc_score(y, X[:, j]) - 0.5) * 2
        except Exception:
            s[j] = 0.0
    return s


def _clean_unique(arr) -> list:
    """Unique non-missing labels, robust to None/NaN object arrays."""
    vals = []
    seen = set()
    for v in arr:
        if v is None:
            continue
        s = str(v)
        if s == "nan" or s == "None":
            continue
        if s not in seen:
            seen.add(s)
            vals.append(v)
    return vals


def _repeatability(X, y, groups) -> np.ndarray:
    """Reward low genuine-pair variation ACROSS nuisance groups (sessions /
    conditions / scripts). Low within-genuine spread across groups = stable."""
    gen = y == 1
    if gen.sum() < 4 or groups is None:
        return np.ones(X.shape[1]) * 0.5
    g = groups[gen]
    Xg = X[gen]
    uniq = _clean_unique(g)
    if len(uniq) < 2:
        return np.ones(X.shape[1]) * 0.5
    group_means = []
    for u in uniq:
        m = Xg[g == u]
        if len(m) > 0:
            group_means.append(np.nanmean(m, axis=0))
    group_means = np.array(group_means)
    across = np.nanstd(group_means, axis=0)
    overall = np.nanstd(Xg, axis=0) + 1e-9
    ratio = across / overall            # low = repeatable across groups
    return np.clip(1.0 - ratio, 0.0, 1.0)


def _nuisance_leakage(X, nuisance_labels) -> np.ndarray:
    """Penalise features that predict a NUISANCE variable (dataset/script/
    condition). Returns a penalty in [0,1]; higher = more leakage = worse.
    Final score uses (1 - penalty)."""
    if nuisance_labels is None:
        return np.zeros(X.shape[1])
    y = np.asarray(nuisance_labels)
    classes = _clean_unique(y)
    if len(classes) < 2:
        return np.zeros(X.shape[1])
    # encode
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc.get(v, -1) for v in y])
    keep = yi >= 0
    pen = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        col = X[keep, j]
        if np.unique(col).size < 2:
            continue
        try:
            # 1-vs-rest AUC averaged -> how well this feature alone predicts nuisance
            aucs = []
            for c in range(len(classes)):
                yb = (yi[keep] == c).astype(int)
                if yb.min() == yb.max():
                    continue
                aucs.append(abs(roc_auc_score(yb, col) - 0.5) * 2)
            pen[j] = float(np.mean(aucs)) if aucs else 0.0
        except Exception:
            pen[j] = 0.0
    return pen


def _perturbation_robustness(rel_cols, base_scores: dict | None = None) -> np.ndarray:
    """Robustness score per RELATIONAL column.

    If `base_scores` (real per-base-feature robustness from re-extraction under
    perturbation) is given, map each relational column to its base feature's
    score. Otherwise fall back to a name-based heuristic.
    """
    if base_scores:
        score = np.full(len(rel_cols), 0.5)
        for i, name in enumerate(rel_cols):
            base = name.split("__")[-1]          # e.g. absdiff__tex_lbp_entropy -> tex_lbp_entropy
            if base in base_scores:
                score[i] = base_scores[base]
            elif name.startswith("vec__"):
                score[i] = 0.6                   # vector summaries: moderately robust
        return score
    # heuristic fallback
    score = np.ones(len(rel_cols)) * 0.5
    robust_tokens = ("con_", "stroke_width", "resolution_stability",
                     "binarization_stability", "fractal", "lbp")
    fragile_tokens = ("curvature", "dir_transitions", "junction", "endpoint")
    for i, name in enumerate(rel_cols):
        if any(t in name for t in robust_tokens):
            score[i] = 0.9
        elif any(t in name for t in fragile_tokens):
            score[i] = 0.3
    return score


def _redundancy_prune(X, candidate_idx, scores, feat_cols, max_per_family=None,
                      corr_thresh=0.9) -> list[int]:
    """Greedy: take highest-scoring feature, drop others correlated > thresh;
    family-aware cap optional. Operates on candidate indices sorted by score."""
    order = sorted(candidate_idx, key=lambda j: -scores[j])
    chosen: list[int] = []
    family_count: dict[str, int] = {}
    Xi, _ = _impute(X)
    for j in order:
        fam = feat_cols[j].split("__")[-1].split("_")[0]
        if max_per_family and family_count.get(fam, 0) >= max_per_family:
            continue
        redundant = False
        for c in chosen:
            a, b = Xi[:, j], Xi[:, c]
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                continue
            r = abs(np.corrcoef(a, b)[0, 1])
            if np.isfinite(r) and r > corr_thresh:
                redundant = True
                break
        if not redundant:
            chosen.append(j)
            family_count[fam] = family_count.get(fam, 0) + 1
    return chosen


# ------------------------------ main entry --------------------------------- #
def run_nirfs(
    train_df: pd.DataFrame,
    feat_cols: list[str],
    cfg: SelectorConfig,
    source_domain_col: str | None = "dataset",
    nuisance_col: str | None = "dataset",
    group_col: str | None = "session_a",
    perturbation_scores: dict | None = None,
    seed: int = 0,
) -> NIRFSResult:
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["label"].to_numpy(dtype=int)
    Xi, _ = _impute(X)
    nfeat = len(feat_cols)

    comps: dict[str, np.ndarray] = {}
    if cfg.use_validity:
        comps["validity"] = _validity(X)
    if cfg.use_discrimination:
        comps["discrimination"] = _discrimination(Xi, y)
    if cfg.use_repeatability:
        groups = train_df[group_col].to_numpy() if group_col in train_df else None
        comps["repeatability"] = _repeatability(Xi, y, groups)
    if cfg.use_nuisance_penalty:
        nz = train_df[nuisance_col].to_numpy() if nuisance_col in train_df else None
        comps["nuisance_keep"] = 1.0 - _nuisance_leakage(Xi, nz)
    if cfg.use_perturbation:
        comps["perturbation"] = _perturbation_robustness(feat_cols, perturbation_scores)

    # combine (geometric-ish mean of enabled components, validity as a hard gate)
    valid_gate = comps.get("validity", np.ones(nfeat))
    stack = [v for k, v in comps.items() if k != "validity"]
    if stack:
        combined = np.prod(np.clip(np.array(stack), 1e-6, None), axis=0) ** (1.0 / len(stack))
    else:
        combined = np.ones(nfeat)
    combined = combined * valid_gate

    # worst-domain wrapper: re-weight by per-source-domain discrimination minimum
    if cfg.use_worst_domain and source_domain_col in train_df:
        doms = train_df[source_domain_col].to_numpy()
        uniq = _clean_unique(doms)
        if len(uniq) >= 2:
            per = []
            for d in uniq:
                m = doms == d
                if y[m].min() != y[m].max():
                    per.append(_discrimination(Xi[m], y[m]))
            if per:
                worst = np.min(np.array(per), axis=0)
                combined = combined * (0.5 + 0.5 * worst)  # reward worst-domain signal

    # bootstrap consensus: re-run selection on writer-clustered resamples
    freq = np.zeros(nfeat)
    rounds = cfg.bootstrap_rounds if cfg.use_bootstrap_consensus else 1
    rng = np.random.default_rng(seed)
    writers = train_df["writer_id_a"].to_numpy() if "writer_id_a" in train_df else np.arange(len(train_df))
    uw = np.unique(writers)
    for _ in range(rounds):
        if cfg.use_bootstrap_consensus and len(uw) > 2:
            chosen_w = rng.choice(uw, size=len(uw), replace=True)
            idx = np.concatenate([np.where(writers == w)[0] for w in chosen_w])
        else:
            idx = np.arange(len(train_df))
        yb = y[idx]
        if yb.min() == yb.max():
            freq += (combined > np.median(combined)).astype(float)
            continue
        disc_b = _discrimination(Xi[idx], yb)
        sb = combined * (0.5 + 0.5 * disc_b)
        cand = list(np.where(valid_gate > 0)[0])
        pruned = _redundancy_prune(Xi[idx], cand, sb, feat_cols,
                                   corr_thresh=0.9) if cfg.use_redundancy else \
            sorted(cand, key=lambda j: -sb[j])
        top = pruned[:max(cfg.subset_size, 25)]
        freq[top] += 1.0
    freq /= rounds

    # final ranking: combined score gated by consensus frequency
    final_score = combined * (0.5 + 0.5 * freq)
    cand = list(np.where(valid_gate > 0)[0])
    if cfg.use_redundancy:
        ranked = _redundancy_prune(Xi, cand, final_score, feat_cols, corr_thresh=0.9)
    else:
        ranked = sorted(cand, key=lambda j: -final_score[j])
    # enforce consensus threshold where possible
    if cfg.use_bootstrap_consensus:
        passing = [j for j in ranked if freq[j] >= cfg.selection_frequency_threshold]
        ranked = passing + [j for j in ranked if j not in passing]

    def take(k):
        return [feat_cols[j] for j in ranked[:k]]

    pareto = {8: take(8), 15: take(15), 25: take(25)}
    selected = take(cfg.subset_size)

    comp_df = pd.DataFrame({"feature": feat_cols})
    for k, v in comps.items():
        comp_df[k] = v
    comp_df["combined"] = combined
    comp_df["consensus_freq"] = freq
    comp_df["final_score"] = final_score
    comp_df = comp_df.sort_values("final_score", ascending=False).reset_index(drop=True)

    log.info("NIRFS: selected %d features (principal subset). Top5: %s",
             len(selected), selected[:5])
    return NIRFSResult(
        selected=selected,
        pareto=pareto,
        component_scores=comp_df,
        selection_frequency={feat_cols[j]: float(freq[j]) for j in range(nfeat)},
        combined_score={feat_cols[j]: float(combined[j]) for j in range(nfeat)},
    )
