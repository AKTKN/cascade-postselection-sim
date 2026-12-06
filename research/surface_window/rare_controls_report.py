"""Summarize the development screen and paired uncertainty on the fixed ensemble."""

import csv

import numpy as np
from data import POINTS, point_dir
from evaluate import resample
from metrics import Policy, area
from rare_controls import DOC, RUN
from select_model import scores, write_csv


def screen():
    with (DOC / "d11_experiment.csv").open() as f:
        trials = list(csv.DictReader(f))
    rows = []
    for fraction, method in sorted(
        {(float(r["fraction"]), r["method"]) for r in trials}
    ):
        subset = [
            r
            for r in trials
            if float(r["fraction"]) == fraction and r["method"] == method
        ]
        means = []
        for seed in sorted({r["seed"] for r in subset}):
            sub = [r for r in subset if r["seed"] == seed]
            means.append(
                [
                    np.mean([float(r[m]) for r in sub])
                    for m in ("normalized_area", "ler20")
                ]
            )
        values = np.array(means)
        rows.append(
            dict(
                method=method,
                success_fraction=fraction,
                train_rows=int(subset[0]["rows"]),
                seeds=len(means),
                mean_area=values[:, 0].mean(),
                min_seed_area=values[:, 0].min(),
                max_seed_area=values[:, 0].max(),
                mean_ler80=values[:, 1].mean(),
            )
        )
    write_csv(DOC / "d11_sampling_summary.csv", rows)
    return rows


def ensemble():
    def metrics(policy, weight, y):
        risk = policy.ranked(weight, weight * y)[0]
        return np.array([area(risk, (weight @ y) / weight.sum()), risk[3]])

    reps = 2000
    sampled = np.zeros((reps, 2, 2))
    point_estimates = np.zeros((2, 2))
    for d, L in POINTS:
        labels, weights, new, old, groups = [], [], [], [], []
        offset = 0
        for split in ("select", "cal"):
            with np.load(point_dir(d, L) / f"{split}.npz") as f:
                y, w, n = f["y"].astype(bool), f["weight"], int(f["shots"])
            with np.load(RUN / f"d{d}_L{L}_{split}_ensemble.npz") as f:
                new.append(f["z"])
            old.append(scores(d, L, split, "expanded", with_ref=False)["wall_multi"])
            labels.append(y)
            weights.append(w)
            groups.append((offset + np.flatnonzero(y), offset + np.flatnonzero(~y), n))
            offset += len(y)
        y = np.concatenate(labels)
        w = np.concatenate(weights)
        models = [Policy(np.concatenate(old)), Policy(np.concatenate(new))]
        for index, m in enumerate(models):
            point_estimates[index] += metrics(m, w, y) / len(POINTS)
        rng = np.random.default_rng([870291, d, L])
        bw = np.empty_like(w)
        for i in range(reps):
            resample(groups, rng, bw)
            for index, m in enumerate(models):
                sampled[i, index] += metrics(m, bw, y) / len(POINTS)
    values = []
    for j, metric in enumerate(
        ("equal_geometry_normalized_area", "equal_geometry_ler80")
    ):
        base, new = point_estimates[:, j]
        delta = sampled[:, 1, j] - sampled[:, 0, j]
        lo, hi = np.quantile(delta, [0.025, 0.975])
        values.append(
            dict(
                metric=metric,
                baseline=base,
                ensemble=new,
                delta=new - base,
                paired_low95=lo,
                paired_high95=hi,
                replicates=reps,
            )
        )
    write_csv(DOC / "all_ensemble_comparison.csv", values)
    return values


if __name__ == "__main__":
    print("d11", screen(), flush=True)
    print("all", ensemble(), flush=True)
