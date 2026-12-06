"""Matched-budget experiments on negative subsampling for rare logical failures.

The Bernoulli circuit and all case labels are identical across methods. Only
the expensive classifier's training rows change. The virtual-gap pilot needs
no fitted parameters. Each original circuit tranche has known inclusion weights.
"""

from pathlib import Path
import resource

import numpy as np
from boost import CatBoostClassifier
from catboost import Pool
from data import POINTS, point_dir
from learn_mixture import arrays, metrics
from select_model import write_csv

RUN = Path("runs/surface-rare-controls")
DOC = Path("docs/research/rare_learning/controls")
BUDGETS = (0.05, 0.20)
SEEDS = (84921, 84922, 84923, 84924)
METHODS = ("uniform_ipw", "uniform_offset", "adaptive_ipw", "adaptive_offset")
TILT = 100.0


def load_geometry(d, rounds, splits):
    rows = []
    for split in splits:
        with np.load(point_dir(d, rounds) / f"{split}.npz") as f:
            x = arrays(d, rounds, split)
            y, w, n = f["y"], f["weight"], int(f["shots"])
            assert np.isclose(w.sum(), n)
        rows.append((x, y, w, n))
    return rows


def quotas(sizes, relative, target):
    """Fixed stratum counts with strictly positive, known inclusion probabilities."""
    lo, hi = 0.0, 1.0 / min(relative)
    for _ in range(60):
        scale = (lo + hi) / 2
        if np.clip(scale * relative * sizes, 1, sizes).sum() < target:
            lo = scale
        else:
            hi = scale
    real = np.clip(hi * relative * sizes, 1, sizes)
    count = np.floor(real).astype(int)
    remainder = int(target - count.sum())
    count[np.argsort(-(real - count))[:remainder]] += 1
    assert count.sum() == target and np.all((count > 0) & (count <= sizes))
    return count


def select_rows(x, y, fraction, adaptive, rng):
    controls = y == 0
    # Column 3 is the physical virtual gap, computed solely from visible checks.
    gap = x[:, 3]
    cuts = np.unique(np.quantile(gap[controls], np.arange(1, 10) / 10))
    bins = np.searchsorted(cuts, gap)
    size = np.bincount(bins[controls], minlength=len(cuts) + 1)
    strength = np.ones(len(size))
    if adaptive:
        # A bounded mixture with uniform coverage preserves representation
        # of the high-gap region where rare accepted failures matter most.
        proxy = np.exp(
            -0.35
            * np.array(
                [np.median(gap[controls & (bins == j)]) for j in range(len(size))]
            )
        )
        strength = 0.25 + 0.75 * proxy / np.average(proxy, weights=size)
    count = quotas(size, strength, round(fraction * sum(size)))
    pi0 = (count / size)[bins]
    selected = ~controls
    for j, n in enumerate(count):
        pool = np.flatnonzero(controls & (bins == j))
        selected[rng.choice(pool, n, replace=False)] = True
    return selected, pi0


def fit(train, method, fraction, seed, steps):
    adaptive = method.startswith("adaptive")
    offset = method.endswith("offset")
    parts = []
    rows = physical = errors = 0
    for geometry, tranches in enumerate(train):
        ng = sum(r[-1] for r in tranches)
        for tranche, (x, y, w, n) in enumerate(tranches):
            rng = np.random.default_rng([seed, geometry, tranche])
            if fraction == 1:
                take, pi0 = np.ones(len(y), bool), np.ones(len(y))
            else:
                take, pi0 = select_rows(x, y, fraction, adaptive, rng)
            labels = y[take]
            weights = w[take] * np.where(labels, TILT, 1.0) / ng
            if offset:
                # The odds of positive vs negative increase by 1/pi0 in the
                # second-stage sample. Its likelihood uses f(x)-log(pi0(x))
                # on BOTH classes. Prediction uses f(x) without the offset.
                base = -np.log(pi0[take])
            else:
                weights /= np.where(labels, 1.0, pi0[take])
                base = np.zeros(len(labels))
            parts.append((x[take], labels, weights, base))
            rows += int(take.sum())
            errors += int(labels.sum())
            physical += n
    data, labels, ws, base = map(np.concatenate, zip(*parts))
    learner = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=steps,
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=9,
        thread_count=1,
        random_seed=793721,
        allow_writing_files=False,
        used_ram_limit="480mb",
        verbose=False,
    )
    learner.fit(Pool(data, labels, weight=ws / ws.mean(), baseline=base))
    return learner, dict(rows=rows, failures=errors, physical_shots=physical)


def main():
    pts = POINTS[:3]
    label = "d11"
    train = [load_geometry(d, L, ["train", "augment"]) for d, L in pts]
    valid = []
    for d, L in pts:
        a = load_geometry(d, L, ["select", "cal"])
        valid.append(tuple(np.concatenate(p) for p in zip(*(r[:3] for r in a))))
    tasks = [(1.0, "all_controls", SEEDS[0])]
    tasks += [
        (frac, method, seed) for seed in SEEDS for frac in BUDGETS for method in METHODS
    ]
    board = []
    for frac, method, seed in tasks:
        model, counts = fit(train, method, frac, seed, 440)
        row = []
        for (d, L), (x, y, w) in zip(pts, valid):
            score = model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
            row.append(
                dict(
                    d=d,
                    L=L,
                    method=method,
                    fraction=frac,
                    seed=seed,
                    **counts,
                    validation_shots=int(round(w.sum())),
                    **metrics(score, w, y),
                )
            )
        board += row
        write_csv(RUN / f"{label}_experiment.csv", board)
        print(
            method,
            frac,
            seed,
            counts,
            np.mean([r["normalized_area"] for r in row]),
            np.mean([r["ler20"] for r in row]),
            "maxRSS_KiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
    DOC.mkdir(parents=True, exist_ok=True)
    write_csv(DOC / f"{label}_experiment.csv", board)


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    main()
