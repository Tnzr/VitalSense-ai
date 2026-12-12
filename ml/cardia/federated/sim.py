"""Federated learning simulation on duplicate-aware splits (research tier only).

Each grouped CV fold's training groups are dealt to ``sites`` simulated clinics
with a Dirichlet(alpha) label skew (small alpha = very different case mixes;
``alpha=inf`` = IID). A multinomial logistic head on the stage 1 features is then
trained four ways and scored on the same held-out test fold:

* ``central``   - pooled data, same optimiser and step budget (upper reference)
* ``fedavg``    - FedAvg: local epochs per round, sample-weighted averaging
* ``fedprox``   - FedAvg plus a proximal term ``mu`` (helps under skew)
* ``local``     - each site trains alone; mean score across sites

Sites share only aggregate statistics (feature sums for standardisation, class
counts for loss weights) and model weights; raw features never leave a site.

  python -m cardia.federated.sim --task lung --class-scheme 6class --sites 4 --alpha 0.5
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

METHODS = ("central", "fedavg", "fedprox", "local")


@dataclass
class Site:
    X: np.ndarray
    y: np.ndarray


def partition_groups(train: pd.DataFrame, sites: int, alpha: float, seed: int) -> List[np.ndarray]:
    """Deal whole groups to sites; returns row indices (into ``train``) per site.

    Groups are dealt per majority label with Dirichlet(alpha) site shares, so a
    repeated recording never spans two sites. Every site gets at least one group.
    """
    rng = np.random.default_rng(seed)
    t = train.reset_index(drop=True)
    labels = t.groupby("group")["target"].agg(lambda s: s.value_counts().idxmax())
    n_groups = len(labels)
    if n_groups < sites:
        raise ValueError(f"{n_groups} training groups cannot cover {sites} sites")
    owner: Dict[str, int] = {}
    for c in sorted(labels.unique()):
        groups = labels[labels == c].index.to_numpy().copy()
        rng.shuffle(groups)
        if math.isinf(alpha):
            for i, g in enumerate(groups):
                owner[g] = int((i + c) % sites)
            continue
        share = rng.dirichlet(np.full(sites, alpha))
        for g, s in zip(groups, rng.choice(sites, size=len(groups), p=share)):
            owner[g] = int(s)
    counts = np.bincount(list(owner.values()), minlength=sites)
    for empty in np.flatnonzero(counts == 0):
        donor = int(np.argmax(counts))
        g = next(g for g, s in owner.items() if s == donor)
        owner[g] = int(empty)
        counts[donor] -= 1
        counts[empty] += 1
    site_of = t["group"].map(owner).to_numpy()
    return [np.flatnonzero(site_of == k) for k in range(sites)]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _grad(W: np.ndarray, X: np.ndarray, y: np.ndarray, cw: np.ndarray, l2: float) -> np.ndarray:
    """Class-weighted cross-entropy gradient; W has a bias row appended.

    Normalised by sample count (not by summed weights) so the n_k-weighted
    FedAvg mean of site gradients equals the pooled gradient.
    """
    Xb = np.hstack([X, np.ones((len(X), 1))])
    P = _softmax(Xb @ W)
    P[np.arange(len(y)), y] -= 1.0
    w = cw[y][:, None]
    g = Xb.T @ (P * w) / len(y)
    reg = l2 * W
    reg[-1] = 0.0
    return g + reg


def _local_train(W, site: Site, cw, steps, lr, l2, mu=0.0, anchor=None) -> np.ndarray:
    W = W.copy()
    for _ in range(steps):
        g = _grad(W, site.X, site.y, cw, l2)
        if mu and anchor is not None:
            g = g + mu * (W - anchor)
        W -= lr * g
    return W


def predict_proba(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return _softmax(np.hstack([X, np.ones((len(X), 1))]) @ W)


def federated_standardise(sites: List[Site]):
    """Global mean/std from per-site sums (what secure aggregation would reveal)."""
    n = sum(len(s.X) for s in sites)
    s1 = sum(s.X.sum(axis=0) for s in sites)
    s2 = sum((s.X.astype(np.float64) ** 2).sum(axis=0) for s in sites)
    mean = s1 / n
    var = s2 / n - mean ** 2
    # (Near-)constant columns keep scale 1, as in StandardScaler; sum-of-squares
    # rounding would otherwise leave a tiny std that blows up held-out values.
    std = np.where(var > 1e-10 * (mean ** 2 + 1.0), np.sqrt(np.maximum(var, 0.0)), 1.0)
    return mean, std


def _class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)


def train_methods(sites: List[Site], n_classes: int, rounds: int = 50, local_steps: int = 5,
                  lr: float = 0.5, l2: float = 1e-3, mu: float = 0.1) -> Dict[str, np.ndarray]:
    """Weights for central/fedavg/fedprox on globally standardised sites."""
    d = sites[0].X.shape[1]
    cw = _class_weights(np.concatenate([s.y for s in sites]), n_classes)
    W0 = np.zeros((d + 1, n_classes))
    sizes = np.array([len(s.y) for s in sites], dtype=float)
    pooled = Site(np.vstack([s.X for s in sites]), np.concatenate([s.y for s in sites]))
    out: Dict[str, object] = {"central": _local_train(W0, pooled, cw, rounds * local_steps, lr, l2)}
    for name, m in (("fedavg", 0.0), ("fedprox", mu)):
        W = W0
        for _ in range(rounds):
            local = [_local_train(W, s, cw, local_steps, lr, l2, m, W) for s in sites]
            W = sum(w * n for w, n in zip(local, sizes)) / sizes.sum()
        out[name] = W
    return out


def train_alone(site: Site, n_classes: int, rounds: int = 50, local_steps: int = 5,
                lr: float = 0.5, l2: float = 1e-3, **_):
    """A site training by itself: its own scaling, class weights and step budget."""
    mean, std = federated_standardise([site])
    W0 = np.zeros((site.X.shape[1] + 1, n_classes))
    W = _local_train(W0, Site((site.X - mean) / std, site.y), _class_weights(site.y, n_classes),
                     rounds * local_steps, lr, l2)
    return W, mean, std


def _score(y, prob, n_classes) -> Dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    pred = prob.argmax(axis=1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
    }


def simulate(feats: pd.DataFrame, manifest: pd.DataFrame, splits, n_classes: int, sites: int = 4,
             alpha: float = 0.5, seed: int = 0, **train_kw) -> dict:
    feat_cols = [c for c in feats.columns if c not in ("sample_id", "target")]
    f = feats.merge(manifest[["sample_id", "group"]], on="sample_id")
    folds = []
    for sp in splits:
        tr = f[f["sample_id"].isin(set(sp.train))].reset_index(drop=True)
        te = f[f["sample_id"].isin(set(sp.test))]
        parts = partition_groups(tr, sites, alpha, seed + sp.fold)
        raw = [Site(tr.loc[idx, feat_cols].to_numpy(np.float64), tr.loc[idx, "target"].to_numpy(int)) for idx in parts]
        mean, std = federated_standardise(raw)
        site_data = [Site((s.X - mean) / std, s.y) for s in raw]
        Xte = (te[feat_cols].to_numpy(np.float64) - mean) / std
        yte = te["target"].to_numpy(int)
        W = train_methods(site_data, n_classes, **train_kw)
        row = {"fold": sp.fold, "site_sizes": [len(s.y) for s in site_data],
               "site_classes": [int(len(np.unique(s.y))) for s in site_data]}
        for m in ("central", "fedavg", "fedprox"):
            row[m] = _score(yte, predict_proba(W[m], Xte), n_classes)
        Xte_raw = te[feat_cols].to_numpy(np.float64)
        loc = []
        for s in raw:
            w, m_s, sd_s = train_alone(s, n_classes, **train_kw)
            loc.append(_score(yte, predict_proba(w, (Xte_raw - m_s) / sd_s), n_classes))
        row["local"] = {k: float(np.mean([s[k] for s in loc])) for k in loc[0]}
        folds.append(row)
    summary = {
        m: {
            k: {"mean": float(np.mean([r[m][k] for r in folds])), "std": float(np.std([r[m][k] for r in folds]))}
            for k in ("balanced_accuracy", "macro_f1")
        }
        for m in METHODS
    }
    return {"sites": sites, "alpha": alpha, "seed": seed, "train": train_kw, "folds": folds, "summary": summary}


def _features(cfg, manifest: pd.DataFrame) -> pd.DataFrame:
    from cardia.features.classical import extract_manifest_features

    path = os.path.join(cfg.out_dir, "federated", f"features_{cfg.task}_{cfg.class_scheme}.csv")
    if os.path.isfile(path) and os.path.getmtime(path) >= max(os.path.getmtime(f) for f in manifest["file_path"]):
        cached = pd.read_csv(path)
        if set(cached["sample_id"]) == set(manifest["sample_id"]):
            cached = cached.set_index("sample_id").loc[manifest["sample_id"]].reset_index()
            if (cached["target"].to_numpy() == manifest["target"].astype(int).to_numpy()).all():
                return cached
    feats = extract_manifest_features(manifest, cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    feats.to_csv(path, index=False)
    return feats


def main(argv: Optional[list] = None) -> int:
    from cardia.cli import get_or_make_splits
    from cardia.config import Config
    from cardia.data.hls_cmds import build_task_manifest, class_names

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", default="lung", choices=["sound", "heart", "lung"])
    ap.add_argument("--class-scheme", default="binary")
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--alpha", type=float, nargs="+", default=[float("inf"), 1.0, 0.3])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-steps", type=int, default=5)
    ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="runs_dedup")
    a = ap.parse_args(argv)

    cfg = Config(task=a.task, stage=1, class_scheme=a.class_scheme, seed=a.seed, out_dir=a.out_dir, device="cpu")
    manifest = build_task_manifest(cfg.data_dir, cfg.task, cfg.class_scheme, out_dir=os.path.join(cfg.out_dir, "manifests"))
    splits = get_or_make_splits(cfg, manifest)
    feats = _features(cfg, manifest)
    n_classes = len(class_names(cfg.task, cfg.class_scheme))
    results = []
    for alpha in a.alpha:
        r = simulate(feats, manifest, splits, n_classes, sites=a.sites, alpha=alpha, seed=a.seed,
                     rounds=a.rounds, local_steps=a.local_steps, mu=a.mu)
        r.update(task=a.task, class_scheme=a.class_scheme)
        results.append(r)
        s = r["summary"]
        print(f"{a.task}/{a.class_scheme} sites={a.sites} alpha={alpha}: " + "  ".join(
            f"{m} {s[m]['balanced_accuracy']['mean']:.3f}±{s[m]['balanced_accuracy']['std']:.3f}" for m in METHODS))
    path = os.path.join(cfg.out_dir, "federated", f"{a.task}_{a.class_scheme}_k{a.sites}_s{a.seed}.json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
