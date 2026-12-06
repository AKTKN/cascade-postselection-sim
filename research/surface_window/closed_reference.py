"""Independent finite-sample upper bounds for pre-fixed closed policies at d=11,L=4."""

import json
import time
import numpy as np
import pymatching
from scipy.stats import beta
from data import point_dir, load_prepared
from hidden_mixture import WORK
from window_cut import NativeGraph, Cut


def main():
    path = point_dir(11, 4)
    p = load_prepared(path / "point")
    training = []
    for split in ("audit", "confirm"):
        with (
            np.load(path / f"{split}_features.npz") as f,
            np.load(path / f"{split}.npz") as a,
        ):
            c = f["costs"]
            training.append((abs(c[:, 0] - c[:, 1]), a["weight"]))
    g, w = map(np.concatenate, zip(*training))
    order = np.argsort(g)
    cw = np.cumsum(w[order])
    cw /= cw[-1]
    alphas = np.array([0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    cuts = g[order][np.searchsorted(cw, 1 - alphas - 0.008)]
    dem = p.circuit.detector_error_model(decompose_errors=True)
    native = pymatching.Matching.from_detector_error_model(dem)
    graph = NativeGraph(dem)
    constrained = Cut(
        graph,
        np.arange(graph.n),
        np.ones(graph.n, bool),
        np.ones(len(graph.left), bool),
    )
    seed = 81597002
    # Increasing the sample size after looking at outcomes would require a new confidence allocation.
    N = 40000000
    counts = np.zeros(len(alphas), int)
    coverage = np.zeros_like(counts)
    visible = failures = 0
    sampler = p.circuit.compile_detector_sampler(seed=seed)
    t = time.monotonic()
    for off in range(0, N, 4096):
        det, o = sampler.sample(
            min(4096, N - off), separate_observables=True, bit_packed=True
        )
        pred = native.decode_batch(det, bit_packed_shots=True)[:, 0]
        fail = (pred ^ o[:, 0]).astype(bool)
        ids = off + np.arange(len(det))
        subsample = ids % 160 == 0
        take = fail | subsample
        full = np.unpackbits(det[take], axis=1, count=graph.n, bitorder="little")
        if len(full):
            c = constrained.class_costs(full)
            accept = abs(c[:, 1:2] - c[:, :1]) >= cuts
            counts += accept[fail[take]].sum(0)
            coverage += accept[subsample[take]].sum(0)
        visible += subsample.sum()
        failures += fail.sum()
        if (off // 4096) % 1000 == 999:
            print(off + len(det), time.monotonic() - t, flush=True)
    # Simultaneous upper bounds at all six coverages; no ratio is formed from a zero count.
    delta = 0.005 / (2 * len(alphas))
    lo = beta.ppf(delta, coverage, visible - coverage + 1)
    hi = beta.ppf(1 - delta, counts + 1, N - counts) / alphas
    rows = [
        dict(
            alpha=a,
            gap_threshold=c,
            accepted_failures=int(e),
            coverage_estimate=v / visible,
            coverage_lower=float(l),
            LER_upper=float(h),
        )
        for a, c, e, v, l, h in zip(alphas, cuts, counts, coverage, lo, hi)
    ]
    out = dict(
        seed=seed,
        shots=N,
        total_failures=int(failures),
        coverage_shots=int(visible),
        rows=rows,
    )
    (WORK / "closed_reference.json").write_text(json.dumps(out, indent=2))
    print(rows, flush=True)


if __name__ == "__main__":
    main()
