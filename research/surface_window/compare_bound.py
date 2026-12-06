"""Simultaneous finite-sample comparison of visible-only lower and closed upper bounds."""

import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import beta
from hidden_mixture import WORK


def lower_mean(sample, delta):
    v = float(sample.mean())
    n = len(sample)
    if not v:
        return 0.0
    if v == 1:
        return delta ** (1 / n)

    def kl(m):
        return xlogy(v, v / m) + xlogy(1 - v, (1 - v) / (1 - m)) - np.log(1 / delta) / n

    return brentq(kl, 1e-25, min(v, 1 - 1e-15))


def compare():
    ref = json.loads((WORK / "closed_reference.json").read_text())
    seeds = (8319401, 8319402, 8319403)
    samples = []
    for seed in seeds:
        with np.load(WORK / f"mixbound_n768_k256_s{seed}.npz") as f:
            assert f["draws"].shape == (64, 768)
            samples.append(f["draws"].mean(axis=0))
    r = np.concatenate(samples)
    grid = np.geomspace(1e-8, 1e-3, 16)
    # Allow dependence between the three runs. Each run starts with iid outer
    # samples; a bound valid for every single run may be combined by averaging.
    delta = 0.005 / (len(samples) * len(grid))
    low = np.mean(
        [
            [lower_mean(np.minimum(block / t, 1.0), delta) for t in grid]
            for block in samples
        ],
        axis=0,
    )
    rows = []
    for row in ref["rows"]:
        a = row["alpha"]
        curve = (low - (1 - a)) * grid / a
        i = curve.argmax()
        # Every top-alpha threshold is nested in the pre-fixed looser policy,
        # hence its failure mass cannot exceed that of the latter.
        ub = (
            beta.ppf(
                1 - 0.005 / (2 * len(ref["rows"])),
                row["accepted_failures"] + 1,
                ref["shots"] - row["accepted_failures"],
            )
            / a
        )
        rows.append(
            dict(
                alpha=a,
                lower=max(0.0, float(curve[i])),
                upper=float(ub),
                closed_coverage_lower=row["coverage_lower"],
                threshold=float(grid[i]),
                rules_out_ten_percent=bool(
                    row["coverage_lower"] >= a and curve[i] > 1.1 * ub
                ),
            )
        )
    (WORK / "information_bound.json").write_text(
        json.dumps(
            dict(
                seeds=seeds,
                outer=len(r),
                inner=256,
                replicas=64,
                simultaneous_confidence=0.99,
                rows=rows,
            ),
            indent=2,
        )
    )
    print(rows, flush=True)


if __name__ == "__main__":
    compare()
