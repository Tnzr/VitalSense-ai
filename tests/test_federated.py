import numpy as np
import pandas as pd

from cardia.data.splits import FoldSplit
from cardia.federated.sim import Site, partition_groups, predict_proba, simulate, train_methods


def _blobs(n=240, d=6, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    X = rng.normal(size=(n, d)) + 2.5 * np.eye(k, d)[y]
    return X, y


def test_partition_keeps_groups_whole_and_covers_every_row():
    t = pd.DataFrame({"group": [f"g{i // 2}" for i in range(60)], "target": [(i // 2) % 3 for i in range(60)]})
    for alpha in (float("inf"), 1.0, 0.1):
        parts = partition_groups(t, sites=4, alpha=alpha, seed=1)
        assert all(len(p) for p in parts)
        rows = np.concatenate(parts)
        assert sorted(rows) == list(range(len(t)))
        owners = [set(t.loc[p, "group"]) for p in parts]
        for i in range(4):
            for j in range(i + 1, 4):
                assert not owners[i] & owners[j]


def test_iid_fedavg_matches_central():
    X, y = _blobs()
    sites = [Site(X[i::4], y[i::4]) for i in range(4)]
    W = train_methods(sites, 3, rounds=30, local_steps=5)
    acc = {m: (predict_proba(W[m], X).argmax(1) == y).mean() for m in ("central", "fedavg", "fedprox")}
    assert acc["central"] > 0.9
    assert abs(acc["fedavg"] - acc["central"]) < 0.03
    assert abs(acc["fedprox"] - acc["central"]) < 0.03


def test_simulate_scores_every_fold_and_method():
    X, y = _blobs(n=120)
    ids = [f"s{i}" for i in range(len(y))]
    feats = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).assign(sample_id=ids, target=y)
    manifest = pd.DataFrame({"sample_id": ids, "group": [f"g{i // 2}" for i in range(len(y))]})
    splits = [FoldSplit(k, [s for i, s in enumerate(ids) if (i // 2) % 2 != k], [], [s for i, s in enumerate(ids) if (i // 2) % 2 == k]) for k in range(2)]
    r = simulate(feats, manifest, splits, 3, sites=3, alpha=0.5, rounds=10)
    assert len(r["folds"]) == 2
    for m in ("central", "fedavg", "fedprox", "local"):
        assert 0.0 <= r["summary"][m]["balanced_accuracy"]["mean"] <= 1.0


def test_fedavg_gradient_equals_pooled_gradient_under_skew():
    from cardia.federated.sim import _class_weights, _grad

    X, y = _blobs(n=90)
    order = np.argsort(y, kind="stable")
    sites = [Site(X[order][i::3][: 10 + 10 * i], y[order][i::3][: 10 + 10 * i]) for i in range(3)]
    pooled_y = np.concatenate([s.y for s in sites])
    cw = _class_weights(pooled_y, 3)
    W = np.random.default_rng(0).normal(size=(X.shape[1] + 1, 3))
    pooled = _grad(W, np.vstack([s.X for s in sites]), pooled_y, cw, 0.0)
    n = np.array([len(s.y) for s in sites], dtype=float)
    avg = sum(_grad(W, s.X, s.y, cw, 0.0) * k for s, k in zip(sites, n)) / n.sum()
    assert np.allclose(avg, pooled)


def test_constant_feature_keeps_unit_scale():
    from cardia.federated.sim import federated_standardise

    X = np.column_stack([np.full(20, 0.1 + 0.2), np.arange(20.0)])
    mean, std = federated_standardise([Site(X, np.zeros(20, int))])
    assert std[0] == 1.0 and std[1] > 1.0


def test_small_scale_feature_is_standardised():
    from cardia.federated.sim import federated_standardise

    x = 0.01 + 1e-5 * np.random.default_rng(0).normal(size=200)
    mean, std = federated_standardise([Site(x[:, None], np.zeros(200, int))])
    assert np.isclose(std[0], x.std(), rtol=1e-3)
