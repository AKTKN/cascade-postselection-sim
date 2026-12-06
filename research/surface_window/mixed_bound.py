import argparse
import numpy as np
import pymatching
import stim
from hidden_mixture import WORK
from hidden_genie import setup
from hidden_risk_bound import lower
from correlated_orbit import CorrelatedOrbit
from projected_gibbs import local_cycles, sweep
from data import point_dir, load_prepared, save


def run(n, k, repeats, seed):
    if min(n, k, repeats) < 1 or k % 4:
        raise ValueError(
            "positive sample counts and a multiple of four inner draws are required"
        )
    p = load_prepared(point_dir(11, 4) / "point")
    proj, silent, tables, defs = setup(p)
    lat, obs, errors = proj.compile_sampler(seed=seed).sample(n, return_errors=True)
    oracle = CorrelatedOrbit(p, defs, errors, len(tables))
    moves, acc = local_cycles(defs, oracle.zset, seed + 1)
    print("local cycles", len(moves), flush=True)
    rng = np.random.default_rng(seed + 2)
    dec = pymatching.Matching.from_detector_error_model(
        p.circuit.detector_error_model(decompose_errors=True)
    )
    ps = np.array([p for ds, o, p in silent])
    tilts = (2, 5, 10, 18)
    banks = []
    for s in tilts:
        dem = stim.DetectorErrorModel()
        for ds, o, prob in silent:
            ts = [stim.target_relative_detector_id(j) for j in ds]
            if o:
                ts.append(stim.target_logical_observable_id(0))
            dem.append("error", s * prob / (1 + (s - 1) * prob), ts)
        dem.append(
            "detector",
            [],
            [stim.target_relative_detector_id(p.circuit.num_detectors - 1)],
        )
        dem.append("logical_observable", [], [stim.target_logical_observable_id(0)])
        banks.append(dem.compile_sampler(seed=seed + 100 + s))
    profile = np.arange(len(ps) + 1)
    rel = np.mean(
        [np.exp(profile * np.log(s) - np.log1p((s - 1) * ps).sum()) for s in tilts],
        axis=0,
    )
    initial = np.column_stack(
        [
            np.packbits(lat[:, : p.circuit.num_detectors], axis=1, bitorder="little"),
            obs[:, 0],
            np.packbits(lat[:, p.circuit.num_detectors :], axis=1, bitorder="little"),
        ]
    )
    original = errors.copy()
    width = (p.circuit.num_detectors + 7) // 8
    ev = np.log([a[0][0] for a, b in tables])
    draws = []
    for r in range(repeats):
        if r:
            states = np.pad(errors, ((0, 0), (0, 1)), constant_values=False)
            for j in range(3):
                order = rng.permutation(len(moves))
                sweep(states, moves[order], acc[order], seed + 1000 + r * 5 + j)
            errors[:] = states[:, :-1]
        values = []
        for i in range(n):
            changed = original[i] ^ errors[i]
            base = initial[i].copy()
            if changed.any():
                base ^= np.bitwise_xor.reduce(oracle.delta[changed], axis=0)
            delta, bw = oracle.draw(i, k, rng, advance=True)
            states = base ^ delta
            parts = []
            for bank in banks:
                hd, ho, err = bank.sample(k // 4, return_errors=True)
                parts.append(
                    (np.packbits(hd, axis=1, bitorder="little"), ho[:, 0], err.sum(1))
                )
            hd, ho, nb = map(np.concatenate, zip(*parts))
            det = states[:, :width] ^ hd
            o = states[:, width] ^ ho
            flags = np.unpackbits(
                states[:, width + 1 :], axis=1, count=len(tables), bitorder="little"
            ).astype(bool)
            even = np.exp((~flags) @ ev)
            for j in np.flatnonzero(flags.any(0)):
                a = np.flatnonzero(flags[:, j])
                prob, hm, om = tables[j][1]
                t = rng.choice(len(prob), size=len(a), p=prob)
                det[a] ^= hm[t]
                o[a] ^= om[t]
            fail = dec.decode_batch(det, bit_packed_shots=True)[:, 0] ^ o
            values.append(np.mean(fail * bw * even / rel[nb]))
        draws.append(values)
        pooled = np.mean(draws, axis=0)
        print(
            r + 1,
            lower(pooled),
            lower(pooled, 0.9),
            np.quantile(pooled, [0.5, 0.8, 0.9]),
            flush=True,
        )
        save(WORK / f"mixbound_n{n}_k{k}_s{seed}.npz", draws=np.array(draws), seed=seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--seed", type=int, default=8213007)
    a = ap.parse_args()
    run(a.n, a.k, a.repeats, a.seed)
