"""Reproducible paired physical samples with uniform case-control retention."""
from pathlib import Path
import argparse
import json
import os
import resource
import time

import numpy as np
import pymatching
import stim

from cascade_postselection.catalog_source import prepare, load_prepared, SURFACE, IDEAL_Z

OUT = Path(os.environ.get("OUT", "runs/surface-competition-20261205"))
POINTS = [(d, L) for d in (11, 13, 15) for L in ((d+2)//3, (d+1)//2, d)]
SPLITS = {"train": (220000, 7000), "select": (100000, 4000),
          "cal": (80000, 5000), "audit": (380000, 10000)}
ARCHIVE = Path("resources/legacy/open_window_learning_d11/open_window_learning/results")


def point_dir(d, L):
    return OUT / f"d{d}_L{L}"


def save(path, **arrays):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)


# Locked before comparing any audit scores. Independent additional paired tranches.
EXTRA_TRAIN = [1200000,900000,450000,2000000,1300000,700000,3200000,1900000,900000]
EXTRA_AUDIT = [4000000,2000000,1400000,6000000,4000000,2000000,12000000,7000000,3000000]


def collect(d, L, extra=False, only=None):
    dest = point_dir(d, L)
    point = prepare(dest / "point", SURFACE, dict(distance=d, rounds=L, memory_basis="Z", p=.005),
                    terminal=IDEAL_Z)
    decoder = pymatching.Matching.from_detector_error_model(point.circuit.detector_error_model(decompose_errors=True))
    index = POINTS.index((d,L))
    tranches = {"augment": (EXTRA_TRAIN[index], 12000), "confirm": (EXTRA_AUDIT[index], 15000)} if extra else SPLITS
    for k, (split, (shots, controls)) in enumerate(tranches.items(), start=4 if extra else 0):
        path = dest / f"{split}.npz"
        if path.exists() or (only and only != split):
            continue
        start = time.monotonic()
        seed = 120510000 + POINTS.index((d, L))*100 + k*2
        sampler = point.circuit.compile_detector_sampler(seed=seed)
        rng = np.random.default_rng(seed+1)
        reservoir_keys = np.empty(0)
        reservoir_ids = np.empty(0, dtype=int)
        reservoir_bits = np.empty((0, (point.circuit.num_detectors+7)//8), dtype=np.uint8)
        reservoir_pred = np.empty(0, dtype=np.uint8)
        cases = []
        for offset in range(0, shots, 2048):
            bits, obs = sampler.sample(min(2048, shots-offset), separate_observables=True, bit_packed=True)
            prediction = decoder.decode_batch(bits, bit_packed_shots=True).ravel()
            failed = (prediction ^ obs[:, 0]).astype(bool)
            ids = offset + np.arange(len(bits))
            cases.append((ids[failed], bits[failed], prediction[failed]))
            pool_keys = np.concatenate([reservoir_keys, rng.random((~failed).sum())])
            chosen = (np.argpartition(pool_keys, controls-1)[:controls] if len(pool_keys)>controls
                      else np.arange(len(pool_keys)))
            reservoir_keys = pool_keys[chosen]
            reservoir_ids = np.concatenate([reservoir_ids, ids[~failed]])[chosen]
            reservoir_bits = np.concatenate([reservoir_bits, bits[~failed]])[chosen]
            reservoir_pred = np.concatenate([reservoir_pred, prediction[~failed]])[chosen]
        ids, bits, pred = [np.concatenate(col) for col in zip(*cases)]
        failures = len(ids)
        order = np.argsort(np.r_[ids, reservoir_ids])
        y = np.r_[np.ones(failures, np.uint8), np.zeros(len(reservoir_ids), np.uint8)][order]
        prediction = np.r_[pred, reservoir_pred][order]
        save(path, ids=np.r_[ids, reservoir_ids][order], packed=np.concatenate([bits, reservoir_bits])[order],
             pred=prediction, obs=prediction^y, y=y, shots=shots, failures=failures, seed=seed,
             weight=np.where(y, 1., (shots-failures)/len(reservoir_ids)))
        print(d, L, split, shots, failures, "seconds", round(time.monotonic()-start, 1),
              "maxRSS_KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--extra",action="store_true")
    parser.add_argument("--only",choices=(*SPLITS,"augment","confirm"))
    args=parser.parse_args()
    collect(*POINTS[args.index], extra=args.extra,only=args.only)
