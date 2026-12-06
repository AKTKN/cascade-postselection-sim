"""Tune rare-event proposal variance using a pilot included in the training budget."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pymatching

from data import load_prepared, point_dir, save
from evaluate import resample
from metrics import Policy, area
from rare_training import (
    COMPONENTS,
    SHOT_BUDGET,
    TEST_SEED,
    TEST_SHOTS,
    TRAIN_SEEDS,
    WORK,
    StripProposal,
    collect,
    fit,
    visible_features,
)


def choose(proposal, counts, target_weight):
    # E_Q[1_F * P/Q * P/Q_candidate] is the second moment of the
    # candidate's per-shot failure estimate. All quantities come from the pilot.
    best = np.inf
    settings = None
    for broad in (1.4, 1.65, 1.9, 2.15):
        for local in (1.8, 2.4, 3.1, 3.8):
            odds = np.array([1.0, broad] + [local] * 4)
            for global_fraction in (0.2, 0.4, 0.6):
                mix = np.array(
                    [0.12, global_fraction] + [(0.88 - global_fraction) / 4] * 4
                )
                second = np.dot(
                    target_weight, proposal.density_weights(counts, odds, mix)
                )
                if second < best:
                    best = second
                    settings = odds, mix
    return settings


def adaptive(d, L, seed):
    WORK.mkdir(exist_ok=True, parents=True)
    path = WORK / f"d{d}_L{L}_adaptive_{seed}_{SHOT_BUDGET}.npz"
    if path.exists():
        return path
    start = time.monotonic()
    point = load_prepared(point_dir(d, L) / "point")
    native = pymatching.Matching.from_detector_error_model(
        point.circuit.detector_error_model(decompose_errors=True)
    )
    prop = StripProposal(point)
    mix = np.full(COMPONENTS, 1 / COMPONENTS)
    bits, labels, weights = [], [], []
    rng = np.random.default_rng([seed, 350])
    control_rate = 6000 / SHOT_BUDGET
    for stage, n in enumerate([30000, SHOT_BUDGET - 30000]):
        pilot_counts, pilot_weights = [], []
        rates = np.rint(n * mix).astype(int)
        assert rates.sum() == n
        for j, size in enumerate(rates):
            sampler = prop.component(j).compile_sampler(seed=seed + 20 * stage + j)
            for off in range(0, size, 1024):
                count = min(1024, size - off)
                det, obs, flags = sampler.sample(
                    count, return_errors=True, bit_packed=True
                )
                y = (
                    native.decode_batch(det, bit_packed_shots=True)[:, 0] ^ obs[:, 0]
                ).astype(bool)
                take = y | (rng.random(count) < control_rate)
                k = prop.counts(flags[take])
                w = prop.density_weights(k, prop.odds, mix)
                if stage == 0:
                    pilot_counts.append(k[y[take]])
                    pilot_weights.append(w[y[take]])
                bits.append(det[take])
                labels.append(y[take])
                weights.append(w)
        if stage == 0:
            prop.odds, mix = choose(
                prop, np.concatenate(pilot_counts), np.concatenate(pilot_weights)
            )
    x = visible_features(point, d, L, np.concatenate(bits))
    y, w = map(np.concatenate, (labels, weights))
    save(
        path,
        x=x,
        y=y,
        w=w,
        control_rate=control_rate,
        shots=SHOT_BUDGET,
        odds=prop.odds,
        mix=mix,
        circuit_sha256=hashlib.sha256(str(point.circuit).encode()).hexdigest(),
        elapsed_s=time.monotonic() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        "adaptive",
        seed,
        int(y.sum()),
        w[y].sum() ** 2 / (w[y] @ w[y]),
        prop.odds,
        mix,
        flush=True,
    )
    return path


def evaluate_adaptive(d, L):
    # Independent seeds for geometric transfer, fixed before its labels are scored.
    offset = 10000 if (d, L) == (15, 5) else 0
    seeds = [s + offset for s in TRAIN_SEEDS]
    test_seed = TEST_SEED + offset
    paths = [adaptive(d, L, s + 61) for s in seeds]
    test = collect(d, L, "test", test_seed, TEST_SHOTS)
    with np.load(test) as raw:
        x, y, n = raw["x"], raw["y"], int(raw["shots"])
    weights = np.where(y, 1.0, (n - y.sum()) / (~y).sum())
    records, policies = [], []
    ensemble = [[], []]
    uniform = []
    for seed, path in zip(seeds, paths):
        base_path = collect(d, L, "uniform", seed, SHOT_BUDGET)
        pair = []
        for p in (base_path, path):
            m = fit(p)
            score = m.predict(x, prediction_type="RawFormulaVal", thread_count=1)
            ensemble[len(pair)].append(score)
            pair.append(Policy(score))
        policies.append(pair)
        ru, ku, *_ = pair[0].ranked(weights, weights * y)
        with np.load(base_path) as f:
            uniform.append(
                dict(
                    seed=seed,
                    failures=int(f["y"].sum()),
                    risk80=ru[3],
                    failures80=ku[3],
                    nAURC=area(ru, y.sum() / n),
                    elapsed_s=float(f["elapsed_s"]),
                )
            )
        r, k, *_ = pair[1].ranked(weights, weights * y)
        with np.load(path) as raw:
            failure = raw["y"]
            w = raw["w"][failure]
            records.append(
                dict(
                    seed=seed + 61,
                    pilot=30000,
                    shots=SHOT_BUDGET,
                    failures=int(failure.sum()),
                    failure_ess=w.sum() ** 2 / (w @ w),
                    weighted_rate=w.sum() / SHOT_BUDGET,
                    odds=raw["odds"].tolist(),
                    mix=raw["mix"].tolist(),
                    elapsed_s=float(raw["elapsed_s"]),
                    rss_kib=int(raw["rss_kib"]),
                    risk80=r[3],
                    failures80=k[3],
                    nAURC=area(r, y.sum() / n),
                )
            )
    rng = np.random.default_rng(928761)
    strata = [(np.flatnonzero(y), np.flatnonzero(~y), n)]
    bw = np.empty_like(weights)
    deltas = []
    for _ in range(1500):
        resample(strata, rng, bw)
        events = bw * y
        prior = events.sum() / n
        diff = []
        for pair in policies:
            a, b = [p.ranked(bw, events)[0] for p in pair]
            diff.append([area(b, prior) - area(a, prior), b[3] - a[3]])
        deltas.append(np.mean(diff, axis=0))
    ensemble_scores = {}
    for method, z in zip(("uniform", "adaptive"), ensemble):
        r, k, *_ = Policy(np.mean(z, axis=0)).ranked(weights, weights * y)
        ensemble_scores[method] = dict(
            nAURC=area(r, y.sum() / n), risk80=r[3], failures80=k[3]
        )
    doc = dict(
        d=d,
        L=L,
        evaluation_seed=test_seed,
        evaluation_shots=n,
        evaluation_failures=int(y.sum()),
        methods=records,
        uniform=uniform,
        ensemble=ensemble_scores,
        bootstrap_test_only_95=np.quantile(deltas, [0.025, 0.975], axis=0).tolist(),
    )
    dst = Path("docs/research/rare_learning/training")
    dst.mkdir(exist_ok=True, parents=True)
    (dst / f"d{d}_L{L}_adaptive.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(doc, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=11)
    parser.add_argument("--L", type=int, default=4)
    opts = parser.parse_args()
    evaluate_adaptive(opts.d, opts.L)
