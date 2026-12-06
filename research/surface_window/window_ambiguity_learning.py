"""Compare sampled and conditional physical training labels on identical visible windows."""

from pathlib import Path
import json
import resource
import time

import numpy as np
import stim
from boost import CatBoostClassifier
from cascade_postselection.window_endpoint import zero_buffer
from data import point_dir, load_prepared, save
from metrics import Policy, area
from select_model import write_csv
from window_ambiguity import REPORT, channels, locations
from window_risk_learning import FreeClassRisk

CACHE = Path("runs/surface-rare-objective/terminal_training")
SEEDS = (8504611, 8504631, 8504651)
SIZES = (4096, 16384, 32768)
TEST_SEED = 8504691
TEST_SIZE = 131072
CHUNK = 256


class StripModel:
    def __init__(self, d=11, length=4):
        self.point = zero_buffer(
            load_prepared(point_dir(d, length) / "point"), require_registered_z=False
        )
        pt = self.point
        coords = pt.circuit.get_detector_coordinates()
        end = max(coords[k][2] for k in pt.visible)
        self.strip = np.array(
            [
                j
                for j, k in enumerate(pt.visible)
                if coords[k][2] == end and coords[k][1] <= 2 and coords[k][0] <= 22
            ][:16]
        )
        self.basis = 1 << np.arange(len(self.strip), dtype=np.uint32)
        assert len(self.strip) == 16
        self.neighbor = []
        for t in (end - 2, end - 1, end):
            for limit in (2, 4):
                self.neighbor.append(
                    np.array(
                        [
                            j
                            for j, k in enumerate(pt.visible)
                            if coords[k][2] == t and coords[k][1] <= limit
                        ]
                    )
                )
        sites, logical = channels(pt)
        bits = sum(1 << int(j) for j in self.strip) | logical
        retained = [s for s in sites if all((v & ~bits) == 0 for v in s[2])]
        compact = {1 << int(k): 1 << j for j, k in enumerate(self.strip)}
        compact[logical] = 1 << len(self.strip)
        width = 1 << len(self.strip)
        atoms = np.arange(2 * width, dtype=np.uint32)
        joint = np.zeros(len(atoms))
        joint[0] = 1.0
        for i, qs, dist, _ in retained:
            dest = np.zeros_like(joint)
            for word, p in dist.items():
                idx = sum(v for k, v in compact.items() if word & k)
                dest += float(p) * joint[atoms ^ idx]
            joint = dest
        assert len(retained) == (90 if d == 11 else 88) and abs(joint.sum() - 1) < 1e-12
        self.joint = joint / joint.sum()
        self.cond = joint[width:] / (joint[:width] + joint[width:])
        included = {(i, qs) for i, qs, _, _ in retained}
        steps = {i for i, qs in included}
        self.bulk = stim.Circuit()
        for i, op in enumerate(pt.circuit.flattened()):
            if i in steps:
                rest = [
                    q for qs, _ in locations(op) if (i, qs) not in included for q in qs
                ]
                if rest:
                    self.bulk.append(op.name, rest, op.gate_args_copy())
            else:
                self.bulk.append(op)
        self.gaps = FreeClassRisk(pt, d, length)

    def strip_features(self, visible):
        # Inference sees total visible checks; the exact prior lookup is evaluated
        # at that total recorded strip signature for both hard and soft learners.
        local = visible[:, self.strip]
        observed = local.astype(np.uint32) @ self.basis
        neighbors = [visible[:, cols].sum(1) for cols in self.neighbor]
        return np.column_stack([local, *neighbors, self.cond[observed]]).astype(
            np.float32
        )

    def features(self, visible):
        x, pred = self.gaps.batch(visible)
        return (
            np.column_stack([x, self.strip_features(visible)]).astype(np.float32),
            x.shape[1],
            pred,
        )

    def training(self, seed, shots=max(SIZES)):
        sampler = self.bulk.compile_detector_sampler(seed=seed)
        rng = np.random.default_rng(seed + 1)
        chunks = []
        for offset in range(0, shots, CHUNK):
            count = min(CHUNK, shots - offset)
            det, o = sampler.sample(count, separate_observables=True)
            joint = rng.choice(len(self.joint), size=count, p=self.joint)
            state = joint % (1 << len(self.strip))
            strip_o = joint >> len(self.strip)
            visible = det[:, self.point.visible]
            visible[:, self.strip] ^= (state[:, None] & self.basis) != 0
            x, width, pred = self.features(visible)
            bulk_residual = pred ^ o[:, 0]
            hard = bulk_residual ^ strip_o
            soft = np.where(bulk_residual, 1.0 - self.cond[state], self.cond[state])
            chunks.append((x, hard, soft))
        x, y, q = map(np.concatenate, zip(*chunks))
        return dict(x=x, y=y, q=q, width=width)

    def evaluation(self, seed=TEST_SEED, shots=TEST_SIZE):
        sampler = self.point.circuit.compile_detector_sampler(seed=seed)
        chunks = []
        for offset in range(0, shots, CHUNK):
            full, obs = sampler.sample(
                min(CHUNK, shots - offset), separate_observables=True
            )
            x, width, pred = self.features(full[:, self.point.visible])
            chunks.append((x, pred ^ obs[:, 0]))
        x, y = map(np.concatenate, zip(*chunks))
        return dict(x=x, y=y, width=width)


def summarize(score, y):
    policy = Policy(score)
    risks, events, _, _ = policy.ranked(np.ones(len(y)), y)
    return dict(ler80=risks[3], nAURC=area(risks, y.mean()), errors80=events[3])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    model = StripModel()
    start = time.monotonic()
    path = CACHE / "eval.npz"
    if not path.exists():
        save(path, **model.evaluation())
    with np.load(path) as f:
        design = f["x"]
        truth = f["y"]
        width = int(f["width"])
    print("evaluation", len(truth), truth.mean(), time.monotonic() - start, flush=True)
    curves = []
    diagnostics = []
    full = {}
    for seed in SEEDS:
        path = CACHE / f"train_{seed}.npz"
        if not path.exists():
            save(path, **model.training(seed))
        with np.load(path) as f:
            x, y, q = f["x"], f["y"], f["q"]
            assert width == int(f["width"])
        for size in SIZES:
            yy, qq = y[:size], q[:size]
            se = np.sqrt(np.sum(qq * (1 - qq))) / size
            diagnostics.append(
                dict(
                    seed=seed,
                    shots=size,
                    hard_rate=yy.mean(),
                    soft_rate=qq.mean(),
                    difference_z=(yy.mean() - qq.mean()) / se,
                    soft_variance=qq.var(),
                    conditional_Bernoulli_variance=np.mean(qq * (1 - qq)),
                )
            )
            for cols, feature_set in ((width, "gap"), (x.shape[1], "gap_strip")):
                for target, values in (("hard", yy), ("soft", qq)):
                    estimator = CatBoostClassifier(
                        loss_function="CrossEntropy",
                        iterations=300,
                        depth=5,
                        l2_leaf_reg=10,
                        learning_rate=0.08,
                        thread_count=1,
                        random_seed=854291,
                        used_ram_limit="520mb",
                        allow_writing_files=False,
                        verbose=False,
                    )
                    estimator.fit(x[:size, :cols], values.astype(float))
                    z = estimator.predict(
                        design[:, :cols],
                        prediction_type="RawFormulaVal",
                        thread_count=1,
                    )
                    row = dict(
                        seed=seed,
                        shots=size,
                        features=feature_set,
                        target=target,
                        **summarize(z, truth),
                    )
                    curves.append(row)
                    if size == max(SIZES):
                        full[seed, feature_set, target] = Policy(z)
                        estimator.save_model(
                            str(CACHE / f"model_{seed}_{feature_set}_{target}.cbm")
                        )
                print(
                    seed,
                    size,
                    feature_set,
                    curves[-2]["nAURC"],
                    curves[-1]["nAURC"],
                    flush=True,
                )
    write_csv(REPORT / "learning_points.csv", curves)
    write_csv(REPORT / "learning_targets.csv", diagnostics)
    boot = []
    rng = np.random.default_rng(8504693)
    for rep in range(300):
        w = rng.poisson(1, len(truth))
        wy = w * truth
        prior = wy.sum() / w.sum()
        for fs in ("gap", "gap_strip"):
            diffs = []
            for seed in SEEDS:
                h = full[seed, fs, "hard"].ranked(w, wy)[0]
                s = full[seed, fs, "soft"].ranked(w, wy)[0]
                diff = s - h
                diffs.append([diff[3], area(diff, prior)])
            boot.append(
                dict(
                    rep=rep,
                    features=fs,
                    ler80=np.mean(diffs, axis=0)[0],
                    nAURC=np.mean(diffs, axis=0)[1],
                )
            )
    means = []
    for size in SIZES:
        for fs in ("gap", "gap_strip"):
            for target in ("hard", "soft"):
                subset = [
                    r
                    for r in curves
                    if (r["shots"], r["features"], r["target"]) == (size, fs, target)
                ]
                means.append(
                    dict(
                        shots=size,
                        features=fs,
                        target=target,
                        **{
                            k: float(np.mean([r[k] for r in subset]))
                            for k in ("ler80", "nAURC")
                        },
                    )
                )
    write_csv(REPORT / "learning_means.csv", means)
    intervals = []
    for fs in ("gap", "gap_strip"):
        sampled = [r for r in boot if r["features"] == fs]
        pair = [r for r in means if r["features"] == fs and r["shots"] == max(SIZES)]
        for key in ("ler80", "nAURC"):
            lo, hi = np.quantile([r[key] for r in sampled], [0.025, 0.975])
            intervals.append(
                dict(
                    features=fs,
                    metric=key,
                    soft_minus_hard=pair[1][key] - pair[0][key],
                    low95=float(lo),
                    high95=float(hi),
                )
            )
    out = dict(
        d=11,
        rounds=4,
        physical_p=0.005,
        buffer=0,
        require_registered_z=False,
        training_seeds=SEEDS,
        test_seed=TEST_SEED,
        test_shots=TEST_SIZE,
        test_failure_rate=float(truth.mean()),
        test_failures=int(truth.sum()),
        free_gap=summarize(-design[:, 4], truth),
        features_base=width,
        features_extended=design.shape[1],
        bootstrap_reps=300,
        paired_intervals=intervals,
        seconds=time.monotonic() - start,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (REPORT / "learning_receipt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
