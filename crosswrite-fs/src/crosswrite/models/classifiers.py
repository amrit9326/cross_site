"""Classifiers (spec Stage 8/10) + the frozen pretrained CNN embedding baseline.

Classical models operate on the RELATIONAL feature table. The CNN-embedding
baseline is separate: it embeds each image with a frozen torchvision backbone,
then classifies the pair from the embedding difference/cosine. GPU used if
available; falls back to CPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..logging_utils import get_logger

log = get_logger()


def build_classifier(name: str):
    name = name.lower()
    if name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    elif name == "svm_linear":
        clf = SVC(kernel="linear", probability=True, class_weight="balanced")
    elif name == "svm_rbf":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced")
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)
    elif name == "gbm":
        clf = GradientBoostingClassifier(random_state=0)
    else:
        raise ValueError(f"Unknown classifier '{name}'")
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])


def fit_predict_proba(name, train_df, eval_df, feat_cols):
    """Fit on train relational rows, return same-writer prob for eval rows."""
    model = build_classifier(name)
    Xtr = train_df[feat_cols].to_numpy(dtype=float)
    ytr = train_df["label"].to_numpy(dtype=int)
    model.fit(Xtr, ytr)
    Xev = eval_df[feat_cols].to_numpy(dtype=float)
    proba = model.predict_proba(Xev)[:, list(model.classes_).index(1)]
    return proba, model


# --------------------------------------------------------------------------- #
# Frozen pretrained CNN embedding baseline                                    #
# --------------------------------------------------------------------------- #
class FrozenCNNEmbedder:
    def __init__(self, backbone: str = "resnet18"):
        import torch
        import torchvision
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = getattr(torchvision.models, "ResNet18_Weights", None)
        w = weights.IMAGENET1K_V1 if weights else None
        net = getattr(torchvision.models, backbone)(weights=w)
        net.fc = torch.nn.Identity()
        net.eval().to(self.device)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        log.info("FrozenCNNEmbedder(%s) on %s", backbone, self.device)

    def embed_paths(self, paths: list[str], batch: int = 32) -> np.ndarray:
        import cv2
        torch = self.torch
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        outs = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            ims = []
            for p in chunk:
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    g = np.zeros((224, 224), np.uint8)
                g = cv2.resize(g, (224, 224))
                ims.append(np.stack([g, g, g], axis=0))
            t = torch.tensor(np.stack(ims), dtype=torch.float32) / 255.0
            t = (t - mean) / std
            with torch.no_grad():
                e = self.net(t.to(self.device)).cpu().numpy()
            outs.append(e)
        return np.concatenate(outs, axis=0)


def cnn_embedding_pair_features(pairs: pd.DataFrame, path_lookup: dict[str, str]) -> pd.DataFrame:
    """Return relational features from frozen embeddings: |ea-eb| summary +
    cosine distance. Symmetric by construction."""
    emb = FrozenCNNEmbedder()
    ids = pd.unique(pd.concat([pairs["sample_id_a"], pairs["sample_id_b"]]))
    paths = [path_lookup[s] for s in ids]
    E = emb.embed_paths(paths)
    idx = {s: i for i, s in enumerate(ids)}
    A = E[[idx[s] for s in pairs["sample_id_a"]]]
    B = E[[idx[s] for s in pairs["sample_id_b"]]]
    absdiff = np.abs(A - B)
    cos = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9)
    df = pd.DataFrame({
        "emb_absdiff_mean": absdiff.mean(1),
        "emb_absdiff_std": absdiff.std(1),
        "emb_l2": np.linalg.norm(A - B, axis=1),
        "emb_cosine_dist": 1.0 - cos,
    }, index=pairs.index)
    for c in ["pair_id", "label", "writer_id_a", "writer_id_b", "dataset", "split", "fold"]:
        if c in pairs.columns:
            df[c] = pairs[c].values
    return df
