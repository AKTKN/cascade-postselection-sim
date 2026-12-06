"""Pairwise learner targeted to high-confidence failures, with geometry-specific comparison pairs."""

import numpy as np
from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, metrics
from catboost import CatBoostRanker


def train(points, tag):
    rng = np.random.default_rng(847127)
    X = []
    Y = []
    group = []
    pairs = []
    start = 0
    for geom, (d, L) in enumerate(points):
        feats = []
        labels = []
        weights = []
        for s in ("train", "augment"):
            feats.append(arrays(d, L, s, True))
            with np.load(point_dir(d, L) / f"{s}.npz") as f:
                labels.append(f["y"])
                weights.append(f["weight"])
        x, y, w = map(np.concatenate, (feats, labels, weights))
        positive = np.flatnonzero(y)
        controls = np.flatnonzero(y == 0)
        # Sixteen broad pairs and sixteen pairs concentrated around the operating
        # region of the fixed virtual-gap ranking, selected without learned scores.
        virt = x[:, 3]
        v = virt[controls]
        edges = np.quantile(v, [0.12, 0.45])
        near = controls[(v >= edges[0]) & (v <= edges[1])]
        pos = rng.choice(positive, size=2048, replace=True)
        for candidates in (controls, near):
            ww = w[candidates]
            neg = rng.choice(
                candidates, size=len(pos) * 16, replace=True, p=ww / ww.sum()
            )
            pairs.append(start + np.column_stack([np.repeat(pos, 16), neg]))
        X.append(x)
        Y.append(y)
        group.append(np.full(len(y), geom))
        start += len(y)
    ranker = CatBoostRanker(
        loss_function="PairLogit",
        iterations=360,
        depth=5,
        l2_leaf_reg=12,
        learning_rate=0.07,
        random_seed=847127,
        allow_writing_files=False,
        verbose=False,
        thread_count=2,
    )
    ranker.fit(
        np.concatenate(X),
        np.concatenate(Y),
        group_id=np.concatenate(group),
        pairs=np.concatenate(pairs),
    )
    ranker.save_model(str(WORK / f"{tag}_pair.cbm"))
    v = []
    for d, L in points:
        z = ranker.predict(arrays(d, L, "select", True), thread_count=1)
        with np.load(point_dir(d, L) / "select.npz") as f:
            w, y = f["weight"], f["y"]
        v.append(metrics(z, w, y)["normalized_area"])
    print(np.mean(v), flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    train(POINTS[:3] if a.pilot else POINTS, "pilot" if a.pilot else "all")
