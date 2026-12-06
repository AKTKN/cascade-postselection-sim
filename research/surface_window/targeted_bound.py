"""Independent, pre-fixed 80%-coverage information-limit check at d=11, L=4."""

import argparse
import json
import time

import numpy as np
import pymatching
from scipy.stats import beta

from compare_bound import lower_mean
from data import load_prepared, point_dir
from hidden_mixture import WORK
from window_cut import Cut, NativeGraph


ALPHA = 0.8
OUTER_SEEDS = (9200000, 9310000, 9420000, 9530000)
OUTER = 256
INNER = 256
REPEATS = 256
TRUNCATION = 1.8e-6
CLOSED_SHOTS = 64000000


def closed():
    point = load_prepared(point_dir(11, 4) / "point")
    dem = point.circuit.detector_error_model(decompose_errors=True)
    graph = NativeGraph(dem)
    cut = Cut(
        graph,
        np.arange(graph.n),
        np.ones(graph.n, bool),
        np.ones(len(graph.left), bool),
    )
    native = pymatching.Matching.from_detector_error_model(dem)

    def gap(packed):
        det = np.unpackbits(packed, axis=1, count=graph.n, bitorder="little")
        c = cut.class_costs(det)
        return np.round(abs(c[:, 0] - c[:, 1]), 6)

    calibration = point.circuit.compile_detector_sampler(seed=9660030)
    values = np.concatenate(
        [gap(calibration.sample(1024, bit_packed=True)) for _ in range(256)]
    )
    threshold = np.quantile(values, 0.196, method="inverted_cdf")
    tie = np.clip(
        (0.804 - np.mean(values > threshold)) / np.mean(values == threshold), 0, 1
    )
    sampler = point.circuit.compile_detector_sampler(seed=9670040)
    random = np.random.default_rng(9680050)
    nobs = coverage = failures = total = 0
    t = time.monotonic()
    for off in range(0, CLOSED_SHOTS, 4096):
        det, obs = sampler.sample(
            min(4096, CLOSED_SHOTS - off), separate_observables=True, bit_packed=True
        )
        f = (native.decode_batch(det, bit_packed_shots=True)[:, 0] ^ obs[:, 0]).astype(
            bool
        )
        subsample = (off + np.arange(len(f))) % 128 == 0
        take = f | subsample
        g = gap(det[take])
        accepted = (g > threshold) | ((g == threshold) & (random.random(len(g)) < tie))
        coverage += sum(accepted[subsample[take]])
        nobs += subsample.sum()
        failures += sum(accepted[f[take]])
        total += f.sum()
        if (off // 4096) % 2000 == 1999:
            print(off + len(det), round(time.monotonic() - t, 1), flush=True)
    lower_cov = beta.ppf(0.0125, coverage, nobs - coverage + 1)
    upper = beta.ppf(1 - 0.0125, failures + 1, CLOSED_SHOTS - failures) / ALPHA
    result = dict(
        shots=CLOSED_SHOTS,
        failures=int(total),
        accepted_failures=int(failures),
        gap_cut=float(threshold),
        tie=float(tie),
        calibration_shots=len(values),
        coverage_n=int(nobs),
        coverage_count=int(coverage),
        coverage_lower=float(lower_cov),
        upper=float(upper),
    )
    (WORK / "targeted_closed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def compare():
    samples = []
    for seed in OUTER_SEEDS:
        with np.load(WORK / f"mixbound_n{OUTER}_k{INNER}_s{seed}.npz") as f:
            if f["draws"].shape != (REPEATS, OUTER):
                raise ValueError("incomplete outer sample")
            samples.append(f["draws"].mean(0))
    clipped = np.minimum(np.concatenate(samples) / TRUNCATION, 1.0)
    lower = max(0.0, (lower_mean(clipped, 0.025) - (1 - ALPHA)) * TRUNCATION / ALPHA)
    ref = json.loads((WORK / "targeted_closed.json").read_text())
    ok = ref["coverage_lower"] >= ALPHA
    result = dict(
        outer_seeds=OUTER_SEEDS,
        outer_per_seed=OUTER,
        inner=INNER,
        replicas=REPEATS,
        confidence=0.95,
        alpha=ALPHA,
        clip=TRUNCATION,
        visible_lower=lower,
        closed=ref,
        coverage_valid=bool(ok),
        excludes_1p1=bool(ok and lower > 1.1 * ref["upper"]),
    )
    (WORK / "targeted_bound.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("closed", "compare"))
    a = ap.parse_args()
    (closed if a.action == "closed" else compare)()
