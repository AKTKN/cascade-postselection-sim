"""The online entry point accepts only packed visible detector rows at the audited order."""

import argparse
import numpy as np
from data import ARCHIVE, POINTS, point_dir, load_prepared, save
from hidden_mixture import HiddenMixture, WORK
from coupled_sectors import CoupledSectors
from predict_visible import Estimator


class VisibleFeatures:
    def __init__(self, d, L, include_coupled=True):
        self.point = load_prepared(point_dir(d, L) / "point")
        self.base = Estimator(d, L, point=self.point)
        self.mixture = HiddenMixture(self.point, d, L, 3)
        self.coupled = CoupledSectors(self.point, d, L) if include_coupled else None

    def batch(self, visible):
        z, wall = self.base.batch(visible, return_wall_features=True)
        mix = self.mixture.batch(visible)
        features = [wall, mix]
        if self.coupled is not None:
            features.append(self.coupled.batch(visible))
        return z, np.column_stack(features).astype(np.float32)


class VisibleEstimator:
    """Frozen score from little-endian packed visible detectors, in prepared order."""

    def __init__(self, d, length):
        from mixture_selection import frozen_rule

        self.rule = frozen_rule()
        coupled = (
            self.rule.method.startswith("all_joint") or self.rule.method == "combined"
        )
        self.features = VisibleFeatures(d, length, include_coupled=coupled)

    def __call__(self, packed):
        n = len(self.features.point.visible)
        if (
            packed.ndim != 2
            or packed.dtype != np.uint8
            or packed.shape[1] != (n + 7) // 8
        ):
            raise ValueError("expected packed uint8 visible detector rows")
        if n % 8 and np.any(packed[:, -1] >> (n % 8)):
            raise ValueError("non-zero visible padding")
        result = []
        for start in range(0, len(packed), 24):
            bits = np.unpackbits(
                packed[start : start + 24], axis=1, bitorder="little", count=n
            )
            result.append(self.rule(*self.features.batch(bits)))
        return np.concatenate(result) if result else np.empty(0)


def cache(i, archive=False):
    d, L = POINTS[i]
    cohort = "archive" if archive else "fresh"
    path = WORK / f"d{d}_L{L}_{cohort}_online.npz"
    if path.exists():
        return
    feat = VisibleFeatures(d, L)
    if archive:
        if d != 11:
            raise ValueError("Caliper cohort requires d=11")
        with np.load(
            ARCHIVE / "d11_casecontrol_test_final" / f"L{L:02}" / "selection.npz"
        ) as f:
            packed = f["visible_packed"]
    else:
        with np.load(WORK / f"d{d}_L{L}_fresh.npz") as f:
            packed = f["packed"]
    out = []
    for j in range(0, len(packed), 24):
        bits = np.unpackbits(packed[j : j + 24], axis=1, bitorder="little")
        bits = (
            bits[:, : len(feat.point.visible)]
            if archive
            else bits[:, feat.point.visible]
        )
        out.append(feat.batch(bits))
    z, x = map(np.concatenate, zip(*out))
    save(path, baseline=z, features=x)
    print(d, L, len(z), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("i", type=int)
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    cache(args.i, args.archive)
