"""Enumerate a small original endpoint strip conditional on independent bulk faults."""

import json
import resource
from types import SimpleNamespace
import numpy as np
import pymatching
import stim
from scipy.optimize import brentq
from scipy.special import rel_entr
from data import point_dir, load_prepared
from window_ambiguity import channels, locations, REPORT, nonnegative_down

SEED = 839711
TRIALS = 512
GRID = np.geomspace(1e-9, 1e-3, 13)


def project():
    source = load_prepared(point_dir(11, 4) / "point")
    n = source.circuit.num_detectors
    point = SimpleNamespace(circuit=source.circuit, visible=tuple(range(n)))
    sites, logical = channels(point)
    coords = source.circuit.get_detector_coordinates()
    bits = [
        i
        for i in range(n)
        if coords[i][2] in (3, 4) and coords[i][0] <= 6 and coords[i][1] <= 4
    ]
    visible = [i for i in bits if i in source.visible]
    hidden = [i for i in bits if i in source.hidden]
    sequence = visible + hidden
    allowed = logical | sum(1 << i for i in sequence)
    subset = [site for site in sites if all(s & ~allowed == 0 for s in site[2])]
    kept = {(i, qs) for i, qs, _, _ in subset}
    complement = stim.Circuit()
    for i, op in enumerate(source.circuit.flattened()):
        if any(k == i for k, _ in kept):
            rest = [q for qs, _ in locations(op) if (i, qs) not in kept for q in qs]
            if rest:
                complement.append(op.name, rest, op.gate_args_copy())
        else:
            complement.append(op)
    compact = {1 << k: 1 << j for j, k in enumerate(sequence)}
    compact[logical] = 1 << len(sequence)
    atoms = np.arange(1 << (len(sequence) + 1), dtype=np.uint32)
    prob = np.zeros(len(atoms))
    prob[0] = 1.0
    for _, _, dist, _ in subset:
        dest = np.zeros_like(prob)
        for sig, p in dist.items():
            local = sum(value for k, value in compact.items() if k & sig)
            p_down = nonnegative_down(float(p))
            dest = nonnegative_down(
                dest + nonnegative_down(prob[atoms ^ local] * p_down)
            )
        prob = dest
    p0, p1 = prob.reshape(2, -1)
    active = np.flatnonzero(p0 + p1 > 0)
    v = active % (1 << len(visible))
    xor = np.zeros((len(active), (n + 7) // 8), np.uint8)
    for j, k in enumerate(sequence):
        xor[:, k // 8] |= (((active >> j) & 1) << (k % 8)).astype(np.uint8)
    return (
        source,
        complement,
        xor,
        v,
        p0[active],
        p1[active],
        len(subset),
        visible,
        hidden,
    )


def lower(n, v, delta):
    if v <= 0:
        return 0.0
    cap = np.log(1 / delta) / n

    def target(a):
        return rel_entr(v, a) + rel_entr(1 - v, 1 - a) - cap

    if target(1e-30) < 0:
        return 0.0
    return brentq(target, 1e-30, v, xtol=1e-30)


def main():
    source, comp, xor, v, p0, p1, ns, visible, hidden = project()
    native = pymatching.Matching.from_detector_error_model(
        source.circuit.detector_error_model(decompose_errors=True)
    )
    sampler = comp.compile_detector_sampler(seed=SEED)
    bulk, obs = sampler.sample(TRIALS, separate_observables=True, bit_packed=True)
    pmass = np.bincount(v, weights=p0 + p1)
    # Leave ample relative margin on all positive reductions before the CI.
    margin = 1 - 1e-10
    vals = []
    for i, (det, o) in enumerate(zip(bulk, obs[:, 0])):
        decoded = native.decode_batch(det ^ xor, bit_packed_shots=True)[:, 0] ^ o
        failed = np.bincount(v, weights=np.where(decoded, p0, p1))
        clipped = np.minimum(failed[:, None] / GRID, pmass[:, None]).sum(0) * margin
        vals.append(clipped)
        if (i + 1) % 128 == 0:
            print(i + 1, np.mean(vals, axis=0), flush=True)
    means = np.mean(vals, axis=0)
    lows = np.array([lower(TRIALS, b, 0.01 / len(GRID)) for b in means])
    curves = []
    for alpha in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
        lo = GRID * (lows - (1 - alpha)) / alpha
        point = GRID * (means - (1 - alpha)) / alpha
        j = lo.argmax()
        curves.append(
            dict(
                coverage=alpha,
                lower99=max(0.0, float(lo[j])),
                empirical_dual=max(0.0, float(point.max())),
                threshold=float(GRID[j]),
            )
        )
    receipt = dict(
        d=11,
        L=4,
        original=True,
        source_sha256=source.receipt["circuit_sha256"],
        trials=TRIALS,
        seed=SEED,
        channels=ns,
        strip_distinct_detector_states=len(xor),
        visible=visible,
        hidden=hidden,
        table_mass=float(pmass.sum()),
        thresholds=GRID.tolist(),
        mean_clipped=means.tolist(),
        lower_mean=lows.tolist(),
        curves=curves,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (REPORT / "original_strip.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
