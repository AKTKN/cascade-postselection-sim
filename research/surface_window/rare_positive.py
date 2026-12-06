"""Draw independent natural failure seeds and a held-out physical circuit cohort."""

import hashlib
from pathlib import Path
import time
import numpy as np
import pymatching
from data import load_prepared, point_dir, save
from rare_training import VisibleWall

WORK = Path("runs/surface-rare-positive")
DOC = Path("docs/research/rare_learning/positive")
TRAIN_SEEDS = (959113, 959213, 959313)
TEST_SEED = 965327
START_SHOTS = 180000
TEST_SHOTS = 2000000


def features(extractor, point, det):
    chunks = []
    for off in range(0, len(det), 64):
        v = np.unpackbits(det[off : off + 64], axis=1, bitorder="little")[
            :, point.visible
        ]
        chunks.append(extractor.batch(v))
    return np.concatenate(chunks)


def context():
    point = load_prepared(point_dir(11, 4) / "point")
    native = pymatching.Matching.from_detector_error_model(
        point.circuit.detector_error_model(decompose_errors=True)
    )
    return point, native, VisibleWall(point, 11, 4)


def collect(point, native, extractor, seed, test):
    path = WORK / f"{'test' if test else 'start'}_{seed}.npz"
    if path.exists():
        return
    t = time.monotonic()
    n, cap = (TEST_SHOTS, 18000) if test else (START_SHOTS, 6000)
    if test:
        engine = point.circuit.compile_detector_sampler(seed=seed)
    else:
        engine = point.raw_dem.flattened().compile_sampler(seed=seed)
    rng = np.random.default_rng([seed, 39])
    rows, cases = [], []
    for offset in range(0, n, 1024):
        count = min(1024, n - offset)
        if test:
            det, obs = engine.sample(count, separate_observables=True, bit_packed=True)
        else:
            det, obs, err = engine.sample(count, return_errors=True, bit_packed=True)
        failed = (
            native.decode_batch(det, bit_packed_shots=True)[:, 0] ^ obs[:, 0]
        ).astype(bool)
        take = failed | (rng.random(count) < cap / n)
        rows.append((det[take], failed[take]))
        if not test:
            cases.append(err[failed])
    det, y = map(np.concatenate, zip(*rows))
    generation = time.monotonic() - t
    x = features(extractor, point, det)
    extra = {} if test else dict(flags=np.concatenate(cases), case_det=det[y])
    save(
        path,
        x=x,
        y=y,
        n=n,
        seed=seed,
        generation_s=generation,
        total_s=time.monotonic() - t,
        circuit_sha256=hashlib.sha256(str(point.circuit).encode()).hexdigest(),
        dem_sha256=hashlib.sha256(str(point.raw_dem.flattened()).encode()).hexdigest(),
        **extra,
    )
    print(path, int(y.sum()), int((~y).sum()), time.monotonic() - t, flush=True)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    point, native, extractor = context()
    for seed in TRAIN_SEEDS:
        collect(point, native, extractor, seed, False)
    collect(point, native, extractor, TEST_SEED, True)
