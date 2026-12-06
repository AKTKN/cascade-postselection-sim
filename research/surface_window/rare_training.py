"""Compare uniform and likelihood-corrected rare-event training at equal shot counts."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pymatching
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp
import stim

from alternatives import Alternatives
from boost import CatBoostClassifier, inputs
from data import load_prepared, point_dir, save
from features import Margins
from metrics import Policy, area
from wall import Wall
from window_cut import NativeGraph

WORK = Path("runs/surface-rare-training")
TRAIN_SEEDS = (920311, 920411, 920511)
TEST_SEED = 918212
SHOT_BUDGET = 180000
TEST_SHOTS = 2000000
COMPONENTS = 6


class StripProposal:
    """Inflate raw Bernoulli odds on paths across the measured logical boundary."""

    def __init__(self, point):
        native = NativeGraph(point.circuit.detector_error_model(decompose_errors=True))
        edges = native.right >= 0
        graph = coo_matrix(
            (np.ones(edges.sum()), (native.left[edges], native.right[edges])),
            shape=(native.n, native.n),
        )
        _, comp = connected_components(graph, directed=False)
        (logical_comp,) = set(comp[native.left[native.logical]])
        coords = point.circuit.get_detector_coordinates()
        boundary = np.array([coords[i][:2] for i in native.left[native.logical]])
        (along,) = np.flatnonzero(np.ptp(boundary, axis=0) == 0)
        transverse = 1 - along
        x_axis = [position[transverse] for position in coords.values()]
        span = max(x_axis) - min(x_axis)
        centers = min(x_axis) + span * np.array([0.125, 0.375, 0.625, 0.875])
        self.raw = point.raw_dem.flattened()
        self.targets = []
        probabilities, selected, strips = [], [], []
        for op in self.raw:
            if op.type != "error":
                continue
            targets = op.targets_copy()
            z = [
                coords[t.val]
                for t in targets
                if t.is_relative_detector_id() and comp[t.val] == logical_comp
            ]
            assert len(z) <= 2
            long_edge = len(z) == 1 or (len(z) == 2 and z[0][along] != z[1][along])
            x = np.mean([c[transverse] for c in z]) if z else -np.inf
            self.targets.append(targets)
            probabilities.append(op.args_copy()[0])
            selected.append(long_edge)
            strips.append(long_edge & (np.abs(x - centers) <= 0.18 * span))
        self.p = np.asarray(probabilities)
        self.groups = np.column_stack(
            [np.zeros(len(self.p), bool), selected, np.asarray(strips)]
        ).T
        self.odds = np.array([1.0, 2.15, 3.8, 3.8, 3.8, 3.8])
        self.masks = np.packbits(self.groups, axis=1, bitorder="little")
        self.lookup = np.unpackbits(
            np.arange(256, dtype=np.uint8)[:, None], axis=1
        ).sum(1)

    def component(self, j):
        if j == 0:
            return self.raw
        dem = stim.DetectorErrorModel()
        s = np.where(self.groups[j], self.odds[j], 1.0)
        q = self.p * s / (1 + self.p * (s - 1))
        for prob, targets in zip(q, self.targets):
            dem.append("error", prob, targets)
        for j in range(self.raw.num_detectors):
            dem.append("detector", [], [stim.target_relative_detector_id(j)])
        dem.append("logical_observable", [], [stim.target_logical_observable_id(0)])
        assert dem.num_errors == self.raw.num_errors
        return dem

    def counts(self, errors):
        return np.column_stack(
            [self.lookup[errors & mask].sum(1) for mask in self.masks]
        )

    def density_weights(self, counts, odds, mix):
        normalizers = np.array(
            [
                np.log1p((scale - 1) * self.p[mask]).sum()
                for scale, mask in zip(odds, self.groups)
            ]
        )
        return np.exp(
            -logsumexp(counts * np.log(odds) - normalizers + np.log(mix), axis=1)
        )

    def weights(self, errors):
        return self.density_weights(
            self.counts(errors), self.odds, np.full(COMPONENTS, 1 / COMPONENTS)
        )


class VisibleWall:
    """Extract the archived wall model's feature columns from visible bits."""

    def __init__(self, point, d, L):
        self.d, self.L = d, L
        self.margins = Margins(point, d, L)
        self.alt = Alternatives(self.margins)
        self.wall = Wall(point, d, L)

    def batch(self, visible):
        x, h = self.margins.online(visible)
        return np.column_stack(
            [
                inputs(self.d, self.L, x, self.alt.online(visible, h), "wall"),
                self.wall.online(visible, h),
            ]
        ).astype(np.float32)


def visible_features(point, d, L, packed):
    extractor = VisibleWall(point, d, L)
    features = []
    for off in range(0, len(packed), 64):
        visible = np.unpackbits(packed[off : off + 64], axis=1, bitorder="little")[
            :, point.visible
        ]
        features.append(extractor.batch(visible))
    return np.concatenate(features)


def collect(d, L, mode, seed, n):
    WORK.mkdir(exist_ok=True, parents=True)
    path = WORK / f"d{d}_L{L}_{mode}_{seed}_{n}.npz"
    if path.exists():
        return path
    start = time.monotonic()
    point = load_prepared(point_dir(d, L) / "point")
    native = pymatching.Matching.from_detector_error_model(
        point.circuit.detector_error_model(decompose_errors=True)
    )
    mixture = mode == "strips"
    proposal = StripProposal(point) if mixture else None
    nc = COMPONENTS if mixture else 1
    assert n % nc == 0
    control_rate = (18000 if mode == "test" else 6000) / n
    rng = np.random.default_rng([seed, 943])
    rows = []
    for j in range(nc):
        if mixture:
            sampler = proposal.component(j).compile_sampler(seed=seed + j + 1)
        else:
            sampler = point.circuit.compile_detector_sampler(seed=seed)
        for off in range(0, n // nc, 1024):
            count = min(1024, n // nc - off)
            if mixture:
                det, obs, errors = sampler.sample(
                    count, return_errors=True, bit_packed=True
                )
            else:
                det, obs = sampler.sample(
                    count, separate_observables=True, bit_packed=True
                )
            pred = native.decode_batch(det, bit_packed_shots=True)[:, 0]
            failed = (pred ^ obs[:, 0]).astype(bool)
            ids = np.flatnonzero(failed | (rng.random(count) < control_rate))
            w = proposal.weights(errors[ids]) if mixture else np.ones(len(ids))
            rows.append((det[ids], failed[ids], w))
    packed, y, w = map(np.concatenate, zip(*rows))
    x = visible_features(point, d, L, packed)
    save(
        path,
        x=x,
        y=y,
        w=w,
        control_rate=control_rate,
        shots=n,
        circuit_sha256=hashlib.sha256(str(point.circuit).encode()).hexdigest(),
        elapsed_s=time.monotonic() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        mode,
        seed,
        n,
        int(y.sum()),
        round((w[y].sum() ** 2) / np.dot(w[y], w[y]), 1),
        flush=True,
    )
    return path


def fit_rows(x, y, weights):
    model = CatBoostClassifier(
        iterations=260,
        depth=4,
        learning_rate=0.06,
        l2_leaf_reg=8,
        random_seed=9324,
        loss_function="Logloss",
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x, y, sample_weight=weights / weights.mean())
    return model


def fit(path):
    checkpoint = path.with_suffix(".cbm")
    if checkpoint.exists():
        model = CatBoostClassifier()
        model.load_model(str(checkpoint))
        return model
    with np.load(path) as raw:
        x, y = raw["x"], raw["y"]
        w = raw["w"] * np.where(y, 100.0, 1 / raw["control_rate"])
    model = fit_rows(x, y, w)
    model.save_model(str(checkpoint))
    return model


def evaluate(d, L):
    data = collect(d, L, "test", TEST_SEED, TEST_SHOTS)
    with np.load(data) as raw:
        x, y, n = raw["x"], raw["y"], int(raw["shots"])
    w = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    results = []
    predictions = {}
    for mode in ("uniform", "strips"):
        for seed in TRAIN_SEEDS:
            train_seed = seed + (31 if mode == "strips" else 0)
            path = collect(d, L, mode, train_seed, SHOT_BUDGET)
            m = fit(path)
            z = m.predict(x, prediction_type="RawFormulaVal", thread_count=1)
            predictions[mode, seed] = z
            r, k, *_ = Policy(z).ranked(w, w * y)
            with np.load(path) as raw:
                a = raw["w"][raw["y"]]
                row = dict(
                    mode=mode,
                    training_seed=train_seed,
                    n=SHOT_BUDGET,
                    failures=len(a),
                    effective_failures=a.sum() ** 2 / np.dot(a, a),
                    weighted_rate=a.sum() / SHOT_BUDGET,
                    elapsed_s=float(raw["elapsed_s"]),
                    estimated_mean_importance_weight=(
                        a.sum() + raw["w"][~raw["y"]].sum() / raw["control_rate"]
                    )
                    / SHOT_BUDGET,
                    rss_kib=int(raw["rss_kib"]),
                    circuit_sha256=str(raw["circuit_sha256"]),
                    nAURC=area(r, y.sum() / n),
                    risk80=r[3],
                    failures80=k[3],
                )
                results.append(row)
            print(row, flush=True)
    from evaluate import resample

    rng = np.random.default_rng(928761)
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
    policies = {k: Policy(z) for k, z in predictions.items()}
    bw = np.empty_like(w)
    deltas = []
    for _ in range(1500):
        resample(strata, rng, bw)
        values = []
        for mode in ("uniform", "strips"):
            pair = []
            for seed in TRAIN_SEEDS:
                r = policies[mode, seed].ranked(bw, bw * y)[0]
                pair.append([area(r, np.dot(bw, y) / n), r[3]])
            values.append(np.mean(pair, axis=0))
        deltas.append(values[1] - values[0])
    out = dict(
        distance=d,
        rounds=L,
        methods=results,
        evaluation_shots=n,
        evaluation_failures=int(y.sum()),
        evaluation_seed=TEST_SEED,
        bootstrap_test_only_95=np.quantile(deltas, [0.025, 0.975], axis=0).tolist(),
    )
    dst = Path("docs/research/rare_learning/training")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"d{d}_L{L}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "test", "evaluate"])
    parser.add_argument("--d", type=int, default=11)
    parser.add_argument("--L", type=int, default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        for s in TRAIN_SEEDS:
            for m in ("uniform", "strips"):
                collect(
                    args.d, args.L, m, s + (31 if m == "strips" else 0), SHOT_BUDGET
                )
    elif args.mode == "test":
        collect(args.d, args.L, "test", TEST_SEED, TEST_SHOTS)
    else:
        evaluate(args.d, args.L)
