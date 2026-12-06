"""Genie lower bound using exact aliases of the *complete* visible syndrome.

Each iid outer draw reveals all projected mechanism parities. Conditional importance
sampling of the unrevealed terminal noise gives a nonnegative weight R with
E[R | V] <= P(closed MWPM fails | V). Thus even ranking R with hindsight supplies
a valid lower bound on the best visible-only selected risk.
"""

import argparse
from collections import defaultdict
from itertools import product

import numpy as np
import pymatching
import stim

from data import point_dir, load_prepared, save
from hidden_mixture import WORK, parity_probability
from hidden_risk_bound import lower


def setup(p):
    n = p.circuit.num_detectors
    V = set(p.visible)
    groups = defaultdict(list)
    for op in p.raw_dem.flattened():
        if op.type == "error":
            ds = tuple(
                sorted(t.val for t in op.targets_copy() if t.is_relative_detector_id())
            )
            o = int(any(t.is_logical_observable_id() for t in op.targets_copy()))
            groups[tuple(j for j in ds if j in V)].append((ds, o, op.args_copy()[0]))
    silent = groups.pop(())
    proj = stim.DetectorErrorModel()
    tables = []
    definitions = []
    for v, alts in groups.items():
        target = [stim.target_relative_detector_id(j) for j in v]
        if len(alts) == 1:
            ds, o, prob = alts[0]
            target = [stim.target_relative_detector_id(j) for j in ds]
            if o:
                target.append(stim.target_logical_observable_id(0))
        else:
            target.append(stim.target_relative_detector_id(n + len(tables)))
            ps = np.array([a[2] for a in alts])
            prob = parity_probability(ps)
            h = np.zeros((len(alts), n + 1), np.uint8)
            for j, (ds, o, _) in enumerate(alts):
                for k in ds:
                    if k not in V:
                        h[j, k] = 1
                h[j, n] = o
            states = np.array(list(product((0, 1), repeat=len(alts))), np.uint8)
            prob_s = np.prod(np.where(states, ps, 1 - ps), axis=1)
            masks = (states @ h) & 1
            tab = []
            for b in [0, 1]:
                take = states.sum(1) % 2 == b
                outcomes, inv = np.unique(masks[take], axis=0, return_inverse=True)
                weights = np.bincount(inv, weights=prob_s[take])
                weights /= weights.sum()
                tab.append(
                    (
                        weights,
                        np.packbits(outcomes[:, :n], axis=1, bitorder="little"),
                        outcomes[:, n],
                    )
                )
            tables.append(tab)
        definitions.append((v, prob, target))
        proj.append("error", prob, target)
    for j in range(n + len(tables)):
        proj.append("detector", [], [stim.target_relative_detector_id(j)])
    proj.append("logical_observable", [], [stim.target_logical_observable_id(0)])
    return proj, silent, tables, definitions


def run(d, L, n, k, seed, cycles=0):
    p = load_prepared(point_dir(d, L) / "point")
    proj, silent, tables, definitions = setup(p)
    latent, obs, errors = proj.compile_sampler(seed=seed).sample(
        n, return_errors=bool(cycles)
    )
    proposals = None
    if cycles == 2:
        from correlated_orbit import CorrelatedOrbit

        proposals = CorrelatedOrbit(p, definitions, errors, len(tables))
    elif cycles:
        from mixture_cycles import CycleProposal

        proposals = CycleProposal(p, definitions, errors, len(tables))
    bulk = np.packbits(latent[:, : p.circuit.num_detectors], axis=1, bitorder="little")
    active = latent[:, p.circuit.num_detectors :]
    assert not any(prob[0].argmax() != 0 for prob, odd in tables if prob[1][0].any())
    dec = pymatching.Matching.from_detector_error_model(
        p.circuit.detector_error_model(decompose_errors=True)
    )
    rng = np.random.default_rng(seed + 1)
    probs = np.array([a[2] for a in silent])
    tilts = (2.0, 5.0, 10.0, 18.0)
    bank = []
    for s in tilts:
        q = s * probs / (1 + (s - 1) * probs)
        dem = stim.DetectorErrorModel()
        for j, (ds, o, _) in enumerate(silent):
            target = [stim.target_relative_detector_id(t) for t in ds]
            if o:
                target.append(stim.target_logical_observable_id(0))
            dem.append("error", q[j], target)
        dem.append(
            "detector",
            [],
            [stim.target_relative_detector_id(p.circuit.num_detectors - 1)],
        )
        dem.append("logical_observable", [], [stim.target_logical_observable_id(0)])
        bank.append(dem.compile_sampler(seed=seed + int(s) + 19))
    counts = 1 + np.arange(len(silent) + 1) * 0
    # Equal mixture of odds-tilted Bernoulli products. Q/P depends only on count.
    profile = np.arange(len(counts))
    rel = np.mean(
        [np.exp(profile * np.log(s) - np.log1p((s - 1) * probs).sum()) for s in tilts],
        axis=0,
    )
    even = np.array([a[0][0] for a, b in tables])
    st = []
    for i, row in enumerate(bulk):
        chunks = []
        for b in bank:
            hd, ho, err = b.sample(k // 4, return_errors=True)
            chunks.append(
                (np.packbits(hd, axis=1, bitorder="little"), ho[:, 0], err.sum(1))
            )
        hd, ho, num = map(np.concatenate, zip(*chunks))
        det = hd ^ row
        o = ho ^ obs[i, 0]
        flags = np.broadcast_to(active[i], (k, len(tables))).copy()
        bulk_weight = 1.0
        if proposals is not None:
            delta, bulk_weight = proposals.draw(i, k, rng)
            det ^= delta[:, : len(row)]
            o ^= delta[:, len(row)].astype(bool)
            flags ^= np.unpackbits(
                delta[:, len(row) + 1 :], axis=1, count=len(tables), bitorder="little"
            ).astype(bool)
        prob_even = np.exp((~flags) @ np.log(even))
        for j in np.flatnonzero(flags.any(0)):
            use = np.flatnonzero(flags[:, j])
            q, hm, om = tables[j][1]
            chosen = rng.choice(len(q), size=len(use), p=q)
            det[use] ^= hm[chosen]
            o[use] ^= om[chosen].astype(bool)
        failed = dec.decode_batch(det, bit_packed_shots=True)[:, 0] ^ o
        st.append(float(np.mean(failed / rel[num] * prob_even * bulk_weight)))
        if (i + 1) % 512 == 0:
            print(
                i + 1,
                np.quantile(st, [0.5, 0.7, 0.8, 0.9]),
                lower(np.array(st)),
                flush=True,
            )
    save(
        WORK / f"genie{int(cycles)}_d{d}_L{L}_n{n}_k{k}_s{seed}.npz",
        r=np.array(st),
        seed=seed,
        tilts=tilts,
    )
    print("final", lower(np.array(st)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=4096)
    a.add_argument("--k", type=int, default=1024)
    a.add_argument("--d", type=int, default=11)
    a.add_argument("--L", type=int, default=4)
    a.add_argument("--seed", type=int, default=8161917)
    a.add_argument("--cycles", type=int, choices=[0, 1, 2], default=0)
    v = a.parse_args()
    if v.k % 4:
        raise ValueError("number of draws must be divisible by four")
    run(v.d, v.L, v.n, v.k, v.seed, v.cycles)
