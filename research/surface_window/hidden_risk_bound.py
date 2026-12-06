"""Lower-bound any visible-only accepted risk via independent visible-silent DEM terms."""

import argparse
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pymatching
import stim
from data import load_prepared, point_dir, save

WORK = Path("runs/surface-hidden-mixture")


def partition(p):
    V = set(p.visible)
    bulk = stim.DetectorErrorModel()
    silent = []
    for op in p.raw_dem.flattened():
        if op.type == "error" and not any(
            t.is_relative_detector_id() and t.val in V for t in op.targets_copy()
        ):
            silent.append(op)
        else:
            bulk.append(op)
    for j in p.hidden:
        bulk.append("detector", [], [stim.target_relative_detector_id(j)])
    bulk.append("logical_observable", [], [stim.target_logical_observable_id(0)])
    return bulk, silent


def offsets(p, terms, order):
    n = p.circuit.num_detectors
    masks = np.zeros((len(terms), n + 1), np.uint8)
    probs = np.array([op.args_copy()[0] for op in terms])
    for j, op in enumerate(terms):
        for t in op.targets_copy():
            masks[j, n if t.is_logical_observable_id() else t.val] ^= 1
    assert not masks[:, p.visible].any()
    odds = probs / (1 - probs)
    base = np.prod(1 - probs)
    masks, obs = np.packbits(masks[:, :n], axis=1, bitorder="little"), masks[:, n]
    offsets = [np.zeros((1, masks.shape[1]), np.uint8)]
    flips = [np.zeros(1, np.uint8)]
    weights = [np.array([base])]
    for k in range(1, order + 1):
        which = np.array(list(combinations(range(len(terms)), k)))
        offsets.append(np.bitwise_xor.reduce(masks[which], axis=1))
        flips.append(np.bitwise_xor.reduce(obs[which], axis=1))
        weights.append(base * np.prod(odds[which], axis=1))
    return np.concatenate(offsets), np.concatenate(flips), np.concatenate(weights)


def lower(q, alpha=0.8, delta=0.005):
    # The DKW inequality simultaneously controls the complete CDF on fresh iid bulk draws.
    eps = np.sqrt(np.log(2 / delta) / (2 * len(q)))
    grid = np.unique(np.r_[0.0, np.geomspace(1e-11, 0.01, 241)])
    means = np.minimum(q[:, None], grid[None, :]).mean(0)
    bounds = (means - (1 - alpha + eps) * grid) / alpha
    i = bounds.argmax()
    return float(bounds[i]), float(grid[i]), float(eps)


def run(d, L, n, order, seed):
    p = load_prepared(point_dir(d, L) / "point")
    dec = pymatching.Matching.from_detector_error_model(
        p.circuit.detector_error_model(decompose_errors=True)
    )
    bulk, terms = partition(p)
    offsets_, flips, weights = offsets(p, terms, order)
    sampler = bulk.compile_sampler(seed=seed)
    path = WORK / f"bound_d{d}_L{L}_n{n}_o{order}_s{seed}.npz"
    det, obs, _ = sampler.sample(n, bit_packed=True)
    q = []
    t = time.monotonic()
    for i in range(n):
        pred = dec.decode_batch(det[i] ^ offsets_, bit_packed_shots=True)[:, 0]
        q.append(float(weights @ (pred ^ flips ^ obs[i, 0])))
        if (i + 1) % 256 == 0:
            print(
                i + 1,
                np.quantile(q, [0.5, 0.8, 0.9]),
                lower(np.array(q)),
                round(time.monotonic() - t, 1),
                flush=True,
            )
    save(
        path,
        q=np.array(q),
        covered_probability=weights.sum(),
        silent_terms=len(terms),
        patterns=len(weights),
        seed=seed,
    )
    print("complete", path, lower(np.array(q)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("d", type=int)
    ap.add_argument("L", type=int)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7940372)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    run(a.d, a.L, a.n, a.order, a.seed)
