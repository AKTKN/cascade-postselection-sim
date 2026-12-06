"""Prepare independent locked test samples, retaining every closed-decoder failure."""

import argparse
import numpy as np
import pymatching
from data import POINTS, point_dir, save, load_prepared
from hidden_mixture import WORK


def collect(i):
    d, L = POINTS[i]
    dest = WORK / f"d{d}_L{L}_fresh.npz"
    if dest.exists():
        return
    p = load_prepared(point_dir(d, L) / "point")
    seed = 81349000 + 31 * i
    N = 1000000
    decoder = pymatching.Matching.from_detector_error_model(
        p.circuit.detector_error_model(decompose_errors=True)
    )
    sampler = p.circuit.compile_detector_sampler(seed=seed)
    # Preselect a uniform subset of all shot IDs, keep every failure as well.
    keep = np.sort(np.random.default_rng(seed + 1).choice(N, 6000, replace=False))
    rows = []
    for off in range(0, N, 1024):
        det, obs = sampler.sample(
            min(1024, N - off), separate_observables=True, bit_packed=True
        )
        pred = decoder.decode_batch(det, bit_packed_shots=True)[:, 0]
        y = pred ^ obs[:, 0]
        ids = off + np.arange(len(y))
        sel = y.astype(bool)
        sampled = (
            keep[np.searchsorted(keep, off) : np.searchsorted(keep, off + len(y))] - off
        )
        sel[sampled] = True
        rows.append((det[sel], obs[sel, 0], pred[sel], ids[sel]))
    det, o, pred, ids = map(np.concatenate, zip(*rows))
    y = o ^ pred
    neg = y == 0
    weight = np.ones(len(y))
    weight[neg] = (N - y.sum()) / neg.sum()
    save(
        dest,
        packed=det,
        obs=o,
        pred=pred,
        y=y,
        weight=weight,
        ids=ids,
        shots=N,
        seed=seed,
    )
    print(d, L, N, int(y.sum()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("i", type=int)
    collect(ap.parse_args().i)
