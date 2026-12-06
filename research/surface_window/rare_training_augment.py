"""Test equal-size supplements to existing uniform training data at d=11, L=4."""

import json
from pathlib import Path

import numpy as np
from boost import CatBoostClassifier, read
from data import point_dir
from evaluate import resample
from metrics import Policy, area
from rare_training import TRAIN_SEEDS, SHOT_BUDGET, TEST_SHOTS, TEST_SEED, WORK


def archive(d, L):
    x, y, w = [], [], []
    shots = 0
    for split in ("train", "augment"):
        x.append(read(d, L, split, "wall", False))
        with np.load(point_dir(d, L) / f"{split}.npz") as raw:
            y.append(raw["y"])
            w.append(raw["weight"])
            shots += int(raw["shots"])
    return tuple(map(np.concatenate, (x, y, w))), shots


def run(d=11, L=4):
    initial, n0 = archive(d, L)
    seed_offset = 10000 if (d, L) == (15, 5) else 0
    test_seed = TEST_SEED + seed_offset
    with np.load(WORK / f"d{d}_L{L}_test_{test_seed}_{TEST_SHOTS}.npz") as raw:
        xt, yt, n = raw["x"], raw["y"], int(raw["shots"])
    wt = np.where(yt, 1.0, (n - yt.sum()) / (~yt).sum())
    policies = {}
    records = []
    modes = [("archive", 0), ("uniform", 0), ("adaptive", 61)]
    if d == 11:
        modes.insert(2, ("strips", 31))
    for mode, offset in modes:
        training = [initial]
        if mode != "archive":
            for seed in TRAIN_SEEDS:
                path = (
                    WORK
                    / f"d{d}_L{L}_{mode}_{seed + offset + seed_offset}_{SHOT_BUDGET}.npz"
                )
                with np.load(path) as raw:
                    y = raw["y"]
                    w = raw["w"] * np.where(y, 1, 1 / raw["control_rate"])
                    training.append((raw["x"], y, w))
        x, y, w = map(np.concatenate, zip(*training))
        weight = w * np.where(y, 100.0, 1.0)
        model = CatBoostClassifier(
            iterations=440,
            depth=5,
            learning_rate=0.06,
            l2_leaf_reg=9,
            random_seed=793721,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(x, y.astype(bool), sample_weight=weight / weight.mean())
        z = model.predict(xt, prediction_type="RawFormulaVal", thread_count=1)
        policy = Policy(z)
        policies[mode] = policy
        r, k, *_ = policy.ranked(wt, wt * yt)
        records.append(
            dict(
                mode=mode,
                shots=n0 + (0 if mode == "archive" else SHOT_BUDGET * len(TRAIN_SEEDS)),
                total_rows=len(y),
                failures=int(y.sum()),
                risk80=r[3],
                failures80=k[3],
                nAURC=area(r, yt.sum() / n),
            )
        )
    rng = np.random.default_rng(930117)
    strata = [(np.flatnonzero(yt), np.flatnonzero(~yt), n)]
    bw = np.empty_like(wt)
    diffs = {method: [] for method in policies if method != "uniform"}
    for _ in range(1500):
        resample(strata, rng, bw)
        b = yt * bw
        curves = {k: p.ranked(bw, b)[0] for k, p in policies.items()}
        prior = b.sum() / n
        base = curves["uniform"]
        for k in diffs:
            r = curves[k]
            diffs[k].append([area(r, prior) - area(base, prior), r[3] - base[3]])
    out = dict(
        original_training_shots=n0,
        added_per_candidate=SHOT_BUDGET * len(TRAIN_SEEDS),
        test_shots=n,
        test_failures=int(yt.sum()),
        test_seed=test_seed,
        methods=records,
        test_only_paired_intervals_vs_uniform={
            k: np.quantile(v, [0.025, 0.975], axis=0).tolist() for k, v in diffs.items()
        },
    )
    dst = Path("docs/research/rare_learning/training")
    dst.mkdir(exist_ok=True, parents=True)
    (dst / f"d{d}_L{L}_augment.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=11)
    parser.add_argument("--L", type=int, default=4)
    args = parser.parse_args()
    run(args.d, args.L)
