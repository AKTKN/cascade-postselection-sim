"""Nested physical-shot learning curves. Freeze architecture, seeds and score before test."""

import json
import numpy as np
from boost import CatBoostClassifier
from data import POINTS, point_dir
from hidden_mixture import WORK
from learn_mixture import arrays, predict, metrics

FRACTIONS = (0.125, 0.25, 0.5, 1.0)
OFFSETS = (0, 316537)
FEATURE_SEED = 793721


def training(fraction, shift):
    X = []
    T = []
    W = []
    stats = []
    for i, (d, L) in enumerate(POINTS):
        point_rows = []
        shots = 0
        for j, split in enumerate(("train", "augment")):
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                n = int(f["shots"])
                ids = f["ids"]
                y = f["y"]
                w = f["weight"]
            size = int(n * fraction)
            shots += size
            start = (
                0
                if shift == 0
                else int(np.random.default_rng([shift, i, j]).integers(n))
            )
            take = ((ids - start) % n) < size
            point_rows.append((arrays(d, L, split)[take], y[take], w[take]))
        x, y, w = map(np.concatenate, zip(*point_rows))
        X.append(x)
        T.append(y)
        W.append((w / w.sum()) * (1 + 99 * y.astype(float)))
        stats.append(dict(d=d, L=L, physical=shots, rows=len(y), failures=int(y.sum())))
    x, y, w = map(np.concatenate, (X, T, W))
    model = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=440,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=9,
        thread_count=2,
        random_seed=FEATURE_SEED,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y.astype(float), sample_weight=w / w.mean())
    return model, stats


def fit():
    board = []
    for frac in FRACTIONS:
        for shift in OFFSETS[:1] if frac == 1 else OFFSETS:
            name = f"scale_{1000 * frac:.0f}_{shift}"
            model, stats = training(frac, shift)
            model.save_model(str(WORK / (name + ".cbm")))
            val = []
            for d, L in POINTS:
                samples = []
                for s in ("select", "cal"):
                    with np.load(point_dir(d, L) / f"{s}.npz") as f:
                        w, y = f["weight"], f["y"]
                    samples.append((predict(model, arrays(d, L, s)), w, y))
                val.append(metrics(*map(np.concatenate, zip(*samples))))
            rec = dict(
                name=name, fraction=frac, shift=shift, training=stats, validation=val
            )
            board.append(rec)
            (WORK / "scaling_fit.json").write_text(json.dumps(board, indent=2))
            print(
                name,
                sum(r["failures"] for r in stats),
                np.mean([r["normalized_area"] for r in val]),
                flush=True,
            )


if __name__ == "__main__":
    fit()
