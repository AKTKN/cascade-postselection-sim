"""Use a larger uniform budget and measure actual workstation cost against strip training."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from metrics import Policy, area
from rare_training import (
    TRAIN_SEEDS,
    TEST_SHOTS,
    TEST_SEED,
    SHOT_BUDGET,
    WORK,
    collect,
    fit,
    fit_rows,
)

UNIFORM_SHOTS = 1200000


def compare(d=11, L=4):
    paths = [collect(d, L, "uniform", s + 77, UNIFORM_SHOTS) for s in TRAIN_SEEDS]
    test = collect(d, L, "test", TEST_SEED, TEST_SHOTS)
    with np.load(test) as f:
        x, y, n = f["x"], f["y"], int(f["shots"])
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    rows = []
    for s, p in zip(TRAIN_SEEDS, paths):
        m = fit(p)
        z = m.predict(x, prediction_type="RawFormulaVal", thread_count=1)
        r, k, *_ = Policy(z).ranked(w, w * y)
        with np.load(p) as f:
            rows.append(
                dict(
                    seed=s + 77,
                    shots=UNIFORM_SHOTS,
                    failures=int(f["y"].sum()),
                    generation_and_features_s=float(f["elapsed_s"]),
                    nAURC=area(r, y.sum() / n),
                    risk80=r[3],
                    failures80=k[3],
                    rss_kib=int(f["rss_kib"]),
                )
            )
    out = dict(method="uniform", test_shots=n, test_seed=TEST_SEED, rows=rows)
    dst = Path("docs/research/rare_learning/training")
    dst.mkdir(exist_ok=True, parents=True)
    (dst / f"d{d}_L{L}_cost.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


def transfer_cost():
    # Predeclared before opening the distance-15 test set. Pool every pair of
    # independently generated uniform runs and sum their measured preparation costs.
    d, L = 15, 5
    test = WORK / f"d15_L5_test_{TEST_SEED + 10000}_{TEST_SHOTS}.npz"
    with np.load(test) as f:
        x, y, n = f["x"], f["y"], int(f["shots"])
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    rows = []
    for pair in combinations(TRAIN_SEEDS, 2):
        parts = []
        elapsed = 0
        for seed in pair:
            with np.load(
                WORK / f"d15_L5_uniform_{seed + 10000}_{SHOT_BUDGET}.npz"
            ) as f:
                labels = f["y"]
                parts.append(
                    (
                        f["x"],
                        labels,
                        np.where(labels, 100.0, 1 / float(f["control_rate"])),
                    )
                )
                elapsed += float(f["elapsed_s"])
        xx, yy, ww = map(np.concatenate, zip(*parts))
        m = fit_rows(xx, yy, ww)
        z = m.predict(x, prediction_type="RawFormulaVal", thread_count=1)
        r, k, *_ = Policy(z).ranked(w, w * y)
        rows.append(
            dict(
                seeds=[s + 10000 for s in pair],
                shots=2 * SHOT_BUDGET,
                failures=int(yy.sum()),
                nAURC=area(r, y.sum() / n),
                risk80=r[3],
                failures80=k[3],
                generation_and_features_s=elapsed,
            )
        )
    out = dict(
        d=d,
        L=L,
        method="uniform - pairs share a training tranche",
        test_shots=n,
        test_seed=TEST_SEED + 10000,
        rows=rows,
    )
    dst = Path("docs/research/rare_learning/training")
    (dst / "d15_L5_cost.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--d15", action="store_true")
    if parser.parse_args().d15:
        transfer_cost()
    else:
        compare()
