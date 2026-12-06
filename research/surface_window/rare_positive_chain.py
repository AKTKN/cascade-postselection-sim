"""Train on states from exact event-conditioned chains and compute-budget controls."""

import json
import resource
import time
import numpy as np
from data import save
from rare_positive import context, features, WORK, DOC, TRAIN_SEEDS
from rare_training import fit_rows

BLOCKS = 8
STEPS = 96
THIN = 12
IID_GRID = (32000, 80000, 160000, 320000, 720000)


def check_detailed_balance():
    # Three independent flags, refreshed in two fixed blocks. Exhaustively verify
    # a nontrivial failure set with two different logical values represented.
    p = np.array([0.02, 0.13, 0.27])
    states = (np.arange(8)[:, None] >> np.arange(3)) & 1
    mass = np.prod(np.where(states, p, 1 - p), axis=1)
    eligible = (states[:, 0] ^ states[:, 1]) | states[:, 2]
    ids = np.flatnonzero(eligible)
    kernel = np.zeros((len(ids), len(ids)))
    for row, i in enumerate(ids):
        for mask in (np.array([0, 1, 0], bool), np.array([1, 0, 1], bool)):
            for col, j in enumerate(ids):
                if i != j and np.array_equal(states[i, ~mask], states[j, ~mask]):
                    kernel[row, col] += 0.5 * np.prod(
                        np.where(states[j, mask], p[mask], 1 - p[mask])
                    )
        kernel[row, row] = 1 - kernel[row].sum()
    flux = mass[ids, None] * kernel
    np.testing.assert_allclose(flux, flux.T, rtol=1e-12, atol=1e-14)


def conditional_samples(point, native, extractor, raw, seed):
    start = time.monotonic()
    dem = point.raw_dem.flattened()
    replay = dem.compile_sampler(seed=seed + 2)
    prior = dem.compile_sampler(seed=seed + 3)
    state = raw["flags"].copy()
    k = len(state)

    def observe(e):
        det, o, _ = replay.sample(len(e), bit_packed=True, recorded_errors_to_replay=e)
        fail = (native.decode_batch(det, bit_packed_shots=True)[:, 0] ^ o[:, 0]).astype(
            bool
        )
        return det, fail

    current, fail = observe(state)
    assert fail.all() and np.array_equal(current, raw["case_det"])
    rng = np.random.default_rng([seed, 1751])
    order = rng.permutation(dem.num_errors)
    blocks = np.packbits(
        np.arange(BLOCKS)[:, None] == (order % BLOCKS), axis=1, bitorder="little"
    )
    moves = accepts = 0
    snapshots = [current.copy()]
    for tick in range(STEPS):
        _, _, fresh = prior.sample(k, bit_packed=True, return_errors=True)
        mask = blocks[rng.integers(BLOCKS, size=k)]
        proposed = state ^ ((state ^ fresh) & mask)
        det, good = observe(proposed)
        accepts += int(good.sum())
        moves += int(np.sum(good & np.any(state != proposed, axis=1)))
        state[good] = proposed[good]
        current[good] = det[good]
        if (tick + 1) % THIN == 0:
            snapshots.append(current.copy())
    simulation_time = time.monotonic() - start
    snapshots = np.stack(snapshots, axis=1)
    all_det = snapshots.reshape(-1, snapshots.shape[-1])
    x = features(extractor, point, all_det).reshape(k, len(snapshots[0]), -1)
    np.testing.assert_allclose(x[:, 0], raw["x"][raw["y"]], atol=1e-5)
    bit = np.unpackbits(all_det, axis=1, bitorder="little")[:, point.visible]
    unique = len(np.unique(np.packbits(bit, axis=1), axis=0))
    return x, dict(
        chains=k,
        states_per_chain=x.shape[1],
        proposals=k * STEPS,
        fraction_accepted=accepts / (k * STEPS),
        fraction_changed=moves / (k * STEPS),
        unique_visible=unique,
        elapsed_s=time.monotonic() - start,
        simulation_s=simulation_time,
        ess=diagnostics(x),
    )


def diagnostics(x):
    """Independent stationary chain clusters; ESS for estimating particular means."""
    k, m = x.shape[:2]
    out = {}
    for key, stat in (
        ("virtual_gap", x[:, :, 3]),
        ("root_cost", x[:, :, 4]),
        ("gap_ge_20", (x[:, :, 3] >= 20).astype(float)),
    ):
        marginal = stat.var(ddof=1)
        chain = stat.mean(axis=1).var(ddof=1)
        # Var(pooled mean) = Var(chain mean)/number of independent chains.
        out[key] = dict(
            ess=float(k * marginal / chain) if chain else None,
            initial_mean=float(stat[:, 0].mean()),
            all_mean=float(stat.mean()),
            nominal=k * m,
        )
    return out


def train(pos, neg, base_n, base_k):
    t = time.monotonic()
    x = np.concatenate([pos, neg])
    y = np.arange(len(x)) < len(pos)
    w = np.where(y, 100.0 * base_k / len(pos), (base_n - base_k) / len(neg))
    model = fit_rows(x, y, w)
    return model, time.monotonic() - t


def iid_batches(point, native, extractor, seed):
    sampler = point.circuit.compile_detector_sampler(seed=seed + 41)
    elapsed = 0.0
    sections = []
    processed = 0
    for limit in IID_GRID:
        ts = time.monotonic()
        packed = []
        for off in range(processed, limit, 1024):
            det, o = sampler.sample(
                min(1024, limit - off), separate_observables=True, bit_packed=True
            )
            f = (
                native.decode_batch(det, bit_packed_shots=True)[:, 0] ^ o[:, 0]
            ).astype(bool)
            if f.any():
                packed.append(det[f])
        sections.append(features(extractor, point, np.concatenate(packed)))
        elapsed += time.monotonic() - ts
        yield limit, np.concatenate(sections), elapsed
        processed = limit


def run(point, native, extractor, seed):
    with np.load(WORK / f"start_{seed}.npz") as file:
        raw = dict(file)
    pos = raw["x"][raw["y"]]
    neg = raw["x"][~raw["y"]]
    k, n = len(pos), int(raw["n"])
    xx, chain = conditional_samples(point, native, extractor, raw, seed)

    def fit(name, pp):
        m, duration = train(pp, neg, n, k)
        path = WORK / f"{seed}_{name}.cbm"
        m.save_model(str(path))
        return duration

    natural_s = fit("initial", pos)
    duplicate_s = fit("duplicate", np.repeat(pos, xx.shape[1], axis=0))
    chain_s = fit("chain", xx.reshape(-1, xx.shape[-1]))
    save(WORK / f"{seed}_chain_features.npz", x=xx)
    chain_budget = chain["elapsed_s"] + chain_s
    initial_total = float(raw["total_s"])
    # All arms receive the same natural seed shots, cases and controls. Measure
    # nested fixed-cost IID alternatives first, then choose the largest completed
    # point below the chain's *additional* generation + training time.
    iid = []
    for count, extra, duration in iid_batches(point, native, extractor, seed):
        train_s = fit(f"iid_{count}", np.concatenate([pos, extra]))
        save(WORK / f"{seed}_iid_{count}_features.npz", x=extra)
        iid.append(
            dict(
                n=count,
                failures=len(extra),
                generation_features_s=duration,
                fit_s=train_s,
                within_budget=bool(duration + train_s <= chain_budget),
            )
        )
    choice = max([r["n"] for r in iid if r["within_budget"]], default=0)
    meta = dict(
        seed=seed,
        n_initialized=n,
        initial_failures=k,
        initial_controls=len(neg),
        initialization_s=initial_total,
        initial_flags_and_label_s=float(raw["generation_s"]),
        circuit_sha256=str(raw["circuit_sha256"]),
        dem_sha256=str(raw["dem_sha256"]),
        initial_fit_s=natural_s,
        duplicate_fit_s=duplicate_s,
        chain_fit_s=chain_s,
        chain=chain,
        chain_budget_s=chain_budget,
        iid=iid,
        iid_selected=choice,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (DOC / f"train_{seed}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(seed, chain, choice, chain_budget, flush=True)


if __name__ == "__main__":
    check_detailed_balance()
    DOC.mkdir(exist_ok=True, parents=True)
    p, dec, v = context()
    for s in TRAIN_SEEDS:
        run(p, dec, v, s)
