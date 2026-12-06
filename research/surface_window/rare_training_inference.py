"""Score only visible detector bits or an existing matching-wall feature prefix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from boost import CatBoostClassifier, read
from data import load_prepared, point_dir
from rare_training import TRAIN_SEEDS, SHOT_BUDGET, WORK, VisibleWall, fit


class AdaptiveWallRanker:
    def __init__(self, d, L):
        if (d, L) not in ((11, 4), (15, 5)):
            raise ValueError("available geometries are (11,4) and (15,5)")
        offset = 10000 if d == 15 else 0
        self.point = load_prepared(point_dir(d, L) / "point")
        self.extractor = VisibleWall(self.point, d, L)
        self.paths = [
            WORK / f"d{d}_L{L}_adaptive_{seed + offset + 61}_{SHOT_BUDGET}.cbm"
            for seed in TRAIN_SEEDS
        ]
        self.models = []
        for path in self.paths:
            model = CatBoostClassifier()
            model.load_model(str(path))
            self.models.append(model)
        self.width = len(self.models[0].feature_names_)

    def scores(self, features):
        """Final model uses arithmetic mean of the three uncalibrated raw logits."""
        if features.ndim != 2 or features.shape[1] < self.width:
            raise ValueError(f"expected a matching-wall prefix of {self.width} columns")
        return np.mean(
            [
                m.predict(
                    features[:, : self.width],
                    prediction_type="RawFormulaVal",
                    thread_count=1,
                )
                for m in self.models
            ],
            axis=0,
        )

    def __call__(self, packed_visible):
        n = len(self.point.visible)
        if (
            packed_visible.dtype != np.uint8
            or packed_visible.ndim != 2
            or packed_visible.shape[1] != (n + 7) // 8
        ):
            raise ValueError("expected little-endian packed visible detector rows")
        if n % 8 and np.any(packed_visible[:, -1] >> (n % 8)):
            raise ValueError("nonzero padding bits")
        if not len(packed_visible):
            return np.empty(0)
        chunks = []
        for off in range(0, len(packed_visible), 64):
            v = np.unpackbits(
                packed_visible[off : off + 64], axis=1, count=n, bitorder="little"
            )
            chunks.append(self.scores(self.extractor.batch(v)))
        return np.concatenate(chunks)


def verify(d, L):
    offset = 10000 if d == 15 else 0
    for seed in TRAIN_SEEDS:
        fit(WORK / f"d{d}_L{L}_adaptive_{seed + offset + 61}_{SHOT_BUDGET}.npz")
    ranker = AdaptiveWallRanker(d, L)
    # Verify deployment against development cache. No held-out outcomes are read.
    xs = read(d, L, "select", "wall", False)[:37]
    with np.load(point_dir(d, L) / "select.npz") as f:
        det = f["packed"][:37]
    v = np.unpackbits(det, axis=1, bitorder="little")[:, ranker.point.visible]
    packed = np.packbits(v, axis=1, bitorder="little")
    cached = ranker.scores(xs)
    replay = np.r_[ranker(packed[:11]), ranker(packed[11:])]
    np.testing.assert_allclose(cached, replay, atol=1e-7, rtol=1e-7)
    out = dict(
        feature_width=ranker.width,
        verification_rows=len(cached),
        maximum_absolute_error=float(np.max(abs(cached - replay))),
        checkpoints={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ranker.paths
        },
    )
    dest = Path("docs/research/rare_learning/training")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / f"d{d}_L{L}_checkpoint.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=11)
    ap.add_argument("--L", type=int, default=4)
    opts = ap.parse_args()
    verify(opts.d, opts.L)
