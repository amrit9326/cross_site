"""Baseline feature selectors (spec Stage 8). All fit on TRAIN pairs only.

Implemented: variance filter, univariate AUC, L1-logistic-regression.
Registered-but-stub (raise NotImplementedError with a clear message): mRMR,
ReliefF, Boruta, RFE, GA -- slots for later depth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression


def _xy(df: pd.DataFrame, feat_cols: list[str]):
    X = df[feat_cols].to_numpy(dtype=float).copy()
    y = df["label"].to_numpy(dtype=int)
    # impute column medians (fit here = train-only by contract)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    return X, y, med


def select_variance(df, feat_cols, k=15, **kw) -> list[str]:
    X, _, _ = _xy(df, feat_cols)
    var = np.nanvar(X, axis=0)
    order = np.argsort(-var)
    return [feat_cols[i] for i in order[:k]]


def select_univariate_auc(df, feat_cols, k=15, **kw) -> list[str]:
    X, y, _ = _xy(df, feat_cols)
    scores = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if y.min() == y.max():
            scores.append(0.5)
            continue
        try:
            a = roc_auc_score(y, col)
        except Exception:
            a = 0.5
        scores.append(abs(a - 0.5))
    order = np.argsort(-np.array(scores))
    return [feat_cols[i] for i in order[:k]]


def select_l1_logreg(df, feat_cols, k=15, C=0.1, **kw) -> list[str]:
    X, y, _ = _xy(df, feat_cols)
    if y.min() == y.max():
        return feat_cols[:k]
    # standardise
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=500)
    clf.fit(Xs, y)
    coef = np.abs(clf.coef_.ravel())
    order = np.argsort(-coef)
    chosen = [feat_cols[i] for i in order if coef[i] > 0][:k]
    return chosen or select_univariate_auc(df, feat_cols, k)


def select_mrmr(df, feat_cols, k=15, **kw) -> list[str]:
    """Minimum-redundancy maximum-relevance (MID variant).
    relevance = |AUC-0.5|; redundancy = mean |corr| with already-selected."""
    X, y, _ = _xy(df, feat_cols)
    if y.min() == y.max():
        return feat_cols[:k]
    rel = np.array([abs((_safe_auc(y, X[:, j])) - 0.5) for j in range(X.shape[1])])
    # correlation matrix (guard constant cols)
    with np.errstate(invalid="ignore"):
        C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(np.abs(C))
    chosen: list[int] = []
    remaining = list(range(X.shape[1]))
    # seed with most relevant
    first = int(np.argmax(rel))
    chosen.append(first)
    remaining.remove(first)
    while remaining and len(chosen) < k:
        best, best_score = None, -np.inf
        for j in remaining:
            red = np.mean([C[j, c] for c in chosen]) if chosen else 0.0
            score = rel[j] - red
            if score > best_score:
                best, best_score = j, score
        chosen.append(best)
        remaining.remove(best)
    return [feat_cols[i] for i in chosen]


def select_relieff(df, feat_cols, k=15, n_neighbors=10, max_samples=400, **kw) -> list[str]:
    """ReliefF: reward features that differ on near-miss (other-class) pairs and
    agree on near-hit (same-class) pairs."""
    X, y, _ = _xy(df, feat_cols)
    if y.min() == y.max():
        return feat_cols[:k]
    rng = np.random.default_rng(0)
    n = X.shape[0]
    idx = rng.choice(n, size=min(max_samples, n), replace=False)
    # normalise feature ranges
    rng_feat = (np.nanmax(X, 0) - np.nanmin(X, 0)) + 1e-9
    W = np.zeros(X.shape[1])
    for i in idx:
        xi, yi = X[i], y[i]
        d = np.sqrt(np.nansum(((X - xi) / rng_feat) ** 2, axis=1))
        d[i] = np.inf
        same = np.where(y == yi)[0]
        diff = np.where(y != yi)[0]
        hits = same[np.argsort(d[same])[:n_neighbors]]
        misses = diff[np.argsort(d[diff])[:n_neighbors]]
        if len(hits):
            W -= np.mean(np.abs(X[hits] - xi) / rng_feat, axis=0)
        if len(misses):
            W += np.mean(np.abs(X[misses] - xi) / rng_feat, axis=0)
    order = np.argsort(-W)
    return [feat_cols[i] for i in order[:k]]


def select_rfe(df, feat_cols, k=15, **kw) -> list[str]:
    """Recursive feature elimination around a linear SVM."""
    from sklearn.feature_selection import RFE
    from sklearn.svm import SVC
    X, y, _ = _xy(df, feat_cols)
    if y.min() == y.max():
        return feat_cols[:k]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    est = SVC(kernel="linear")
    rfe = RFE(est, n_features_to_select=min(k, X.shape[1]), step=0.1)
    rfe.fit((X - mu) / sd, y)
    return [feat_cols[i] for i in np.where(rfe.support_)[0]]


def select_boruta(df, feat_cols, k=15, n_iter=30, **kw) -> list[str]:
    """Lightweight Boruta: a feature is 'confirmed' if its RF importance beats
    the best SHADOW (permuted-copy) importance more often than chance."""
    from sklearn.ensemble import RandomForestClassifier
    X, y, _ = _xy(df, feat_cols)
    if y.min() == y.max():
        return feat_cols[:k]
    rng = np.random.default_rng(0)
    hits = np.zeros(X.shape[1])
    for _ in range(n_iter):
        shadow = X.copy()
        for j in range(shadow.shape[1]):
            shadow[:, j] = rng.permutation(shadow[:, j])
        Z = np.hstack([X, shadow])
        rf = RandomForestClassifier(n_estimators=100, random_state=0)
        rf.fit(Z, y)
        imp = rf.feature_importances_
        real_imp, shadow_imp = imp[:X.shape[1]], imp[X.shape[1]:]
        hits += (real_imp > shadow_imp.max()).astype(float)
    conf = np.where(hits >= 0.5 * n_iter)[0]
    if len(conf) >= k:
        order = conf[np.argsort(-hits[conf])]
        return [feat_cols[i] for i in order[:k]]
    # top up with next-best by hit rate
    order = np.argsort(-hits)
    return [feat_cols[i] for i in order[:k]]


def select_ga(df, feat_cols, k=15, pop=24, gens=20, seed=0, **kw) -> list[str]:
    """Genetic-algorithm wrapper optimising inner-CV AUC of a fixed-size subset."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    X, y, _ = _xy(df, feat_cols)
    nf = X.shape[1]
    k = min(k, nf)
    if y.min() == y.max():
        return feat_cols[:k]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    rng = np.random.default_rng(seed)

    def fitness(mask):
        cols = np.where(mask)[0]
        if len(cols) == 0:
            return 0.0
        try:
            return cross_val_score(LogisticRegression(max_iter=300),
                                   Xs[:, cols], y, cv=3, scoring="roc_auc").mean()
        except Exception:
            return 0.0

    def rand_mask():
        m = np.zeros(nf, bool)
        m[rng.choice(nf, size=k, replace=False)] = True
        return m

    population = [rand_mask() for _ in range(pop)]
    for _ in range(gens):
        scored = sorted(population, key=fitness, reverse=True)
        elite = scored[: pop // 4]
        children = []
        while len(children) < pop - len(elite):
            a, b = elite[rng.integers(len(elite))], elite[rng.integers(len(elite))]
            child = np.where(rng.random(nf) < 0.5, a, b)
            # repair to exactly k selected
            on = np.where(child)[0]
            if len(on) > k:
                child[rng.choice(on, len(on) - k, replace=False)] = False
            elif len(on) < k:
                off = np.where(~child)[0]
                child[rng.choice(off, k - len(on), replace=False)] = True
            # mutation
            if rng.random() < 0.3:
                i_on = rng.choice(np.where(child)[0])
                i_off = rng.choice(np.where(~child)[0])
                child[i_on], child[i_off] = False, True
            children.append(child)
        population = elite + children
    best = max(population, key=fitness)
    return [feat_cols[i] for i in np.where(best)[0]]


def _safe_auc(y, col):
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(y, col)
    except Exception:
        return 0.5


SELECTORS = {
    "variance": select_variance,
    "univariate_auc": select_univariate_auc,
    "l1_lr": select_l1_logreg,
    "mrmr": select_mrmr,
    "relieff": select_relieff,
    "boruta": select_boruta,
    "rfe": select_rfe,
    "ga": select_ga,
}


def get_selector(name: str):
    if name not in SELECTORS:
        raise ValueError(f"Unknown selector '{name}'. Available: {sorted(SELECTORS)}")
    return SELECTORS[name]
