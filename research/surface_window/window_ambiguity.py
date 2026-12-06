"""A finite, physical-channel lower bound for any visible-only window policy."""

from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import hashlib
import json
import resource

import numpy as np
import stim
from data import point_dir, load_prepared
from cascade_postselection.window_endpoint import circuit_text, zero_buffer

REPORT = Path("docs/research/rare_learning/window_bound")
COVERAGE = (50, 70, 75, 80, 85, 90, 95, 100)


def locations(op):
    """Enumerate the mutually exclusive outcomes of each independent gate instance."""
    width = 2 if op.name.endswith("2") else 1
    branches = list(product(range(4), repeat=width))[1:]
    args = list(map(Fraction.from_float, op.gate_args_copy()))
    if op.name == "X_ERROR":
        probs = [args[0], 0, 0]
    elif op.name.startswith("PAULI_CHANNEL"):
        probs = args
    else:
        assert op.name in ("DEPOLARIZE1", "DEPOLARIZE2")
        probs = [args[0] / len(branches)] * len(branches)
    assert len(probs) == len(branches)
    outcomes = [((0,) * width, 1 - sum(probs))]
    outcomes += [(branch, p) for branch, p in zip(branches, probs) if p]
    assert min(p for _, p in outcomes) >= 0 and sum(p for _, p in outcomes) == 1
    qubits = [t.value for t in op.targets_copy()]
    for start in range(0, len(qubits), width):
        yield tuple(qubits[start : start + width]), outcomes


def channels(point):
    ops = list(point.circuit.flattened())
    rounds = [i for i, op in enumerate(ops) if op.name == "MR"]
    marked = stim.Circuit()
    ticks = {}
    for i, op in enumerate(ops):
        if (
            i > rounds[-2]
            and stim.gate_data(op.name).is_noisy_gate
            and not op.num_measurements
        ):
            ticks[i] = marked.num_ticks
            marked.append("TICK")
        marked.append(op)
    targets = [stim.target_relative_detector_id(j) for j in point.visible]
    logical = 1 << len(targets)
    targets.append(stim.target_logical_observable_id(0))
    bit = {t: 1 << k for k, t in enumerate(targets)}
    regions = marked.detecting_regions(targets=targets, ticks=list(ticks.values()))
    sites = []
    for i, tick in ticks.items():
        masks = [[0] * 4 for _ in range(marked.num_qubits)]
        for target, times in regions.items():
            pauli = times.get(tick)
            if pauli is None:
                continue
            for q in pauli.pauli_indices():
                for k in (1, 2, 3):
                    if k != pauli[q]:
                        masks[q][k] ^= bit[target]
        for qs, outcomes in locations(ops[i]):
            dist = Counter()
            responses = {}
            for branch, prob in outcomes:
                sig = 0
                for q, k in zip(qs, branch):
                    sig ^= masks[q][k]
                dist[sig] += prob
                responses[branch] = sig
            if len(dist) > 1:
                sites.append((i, qs, dict(dist), responses))
    return sites, logical


def verify_injections(point, retained, logical):
    """Independently force every included fault through the ideal Clifford circuit."""
    c = point.circuit.flattened()
    prefix, suffix = {}, {}
    pauli_target = [None, stim.target_x, stim.target_y, stim.target_z]
    tested = 0
    for i, qs, dist, responses in retained:
        if i not in prefix:
            prefix[i] = c[:i].without_noise()
            suffix[i] = c[i + 1 :].without_noise()
        for branch, expected in responses.items():
            if not any(branch):
                continue
            test = prefix[i].copy()
            targets = [pauli_target[k](q) for k, q in zip(branch, qs) if k]
            test.append("E", targets, 1.0)
            test += suffix[i]
            det, obs = test.compile_detector_sampler(seed=43983).sample(
                1, separate_observables=True
            )
            v = sum(1 << int(k) for k in np.flatnonzero(det[0, point.visible]))
            actual = v | (logical if obs[0, 0] else 0)
            if actual != expected:
                raise ValueError(
                    f"forced-response mismatch at instruction {i}, qubits {qs}, {branch}"
                )
            tested += 1
    return tested


def nonnegative_down(x):
    """Round toward zero following a round-to-nearest nonnegative operation."""
    return np.nextafter(x, 0.0)


def bound(point, sites, logical, positions):
    bitset = sum(1 << k for k in positions)
    retained = [s for s in sites if all((v & ~(bitset | logical)) == 0 for v in s[2])]
    cases = verify_injections(point, retained, logical)
    import networkx as nx

    collisions = nx.Graph()
    signatures = set()
    for j, first in enumerate(retained):
        for h, second in enumerate(retained[:j]):
            for signature in first[2]:
                if signature & (logical - 1) and signature ^ logical in second[2]:
                    collisions.add_edge(j, h)
                    signatures.add(signature & (logical - 1))
    atoms = np.arange(1 << (len(positions) + 1), dtype=np.uint32)
    compact = {1 << k: 1 << j for j, k in enumerate(positions)}
    compact[logical] = 1 << len(positions)

    def code(sig):
        return sum(value for k, value in compact.items() if sig & k)

    lower = np.zeros(len(atoms))
    lower[0] = 1.0
    upper = lower.copy()
    for _, _, dist, _ in retained:
        nxt = np.zeros_like(lower)
        hi = np.zeros_like(upper)
        for sig, exact in dist.items():
            # This also rounds down identity probabilities and merged alternatives.
            p = nonnegative_down(float(exact))
            index = atoms ^ code(sig)
            term = nonnegative_down(lower[index] * p)
            nxt = nonnegative_down(nxt + term)
            high_term = np.nextafter(
                upper[index] * np.nextafter(float(exact), np.inf), np.inf
            )
            hi = np.nextafter(hi + high_term, np.inf)
        lower, upper = nxt, hi
    p0, p1 = lower.reshape(2, -1)
    mass = nonnegative_down(p0 + p1)
    error = np.minimum(p0, p1)
    hi0, hi1 = upper.reshape(2, -1)
    upper_mass = np.nextafter(hi0 + hi1, np.inf)
    pointwise_floor = nonnegative_down(error / upper_mass).min()
    active = mass > 0
    risk = error[active] / mass[active]
    order = risk.argsort()
    ordered = risk[order]
    right = np.cumsum(mass[active][order])
    rows = []
    for pct in COVERAGE:
        alpha = Fraction(pct, 100)
        cut = min(np.searchsorted(right, float(alpha)), len(ordered) - 1)
        threshold = float(ordered[cut])
        # Any t gives a valid dual bound, including a numerically selected t.
        # Sum lower atoms as exact rationals; subtract (1-alpha)*t exactly.
        summands = np.minimum(error, nonnegative_down(threshold * mass))
        lower_sum = sum(map(Fraction.from_float, summands), Fraction(0))
        floor = (lower_sum - (1 - alpha) * Fraction.from_float(threshold)) / alpha
        rows.append(
            dict(
                coverage=float(alpha),
                dual_threshold=threshold,
                certified_LER_lower=float(nonnegative_down(float(floor))),
            )
        )
    return dict(
        detectors=[point.visible[k] for k in positions],
        retained_sites=len(retained),
        nontrivial_terminal_sites=len(sites),
        terminal_sites_with_logical_response=sum(
            any(s & logical for s in g) for _, _, g, _ in sites
        ),
        retained_sites_with_logical_response=sum(
            any(s & logical for s in g) for _, _, g, _ in retained
        ),
        checked_nonidentity_branches=cases,
        number_of_states=len(atoms),
        ambiguous_nonempty_signatures=len(signatures),
        ambiguous_unordered_site_pairs=collisions.number_of_edges(),
        maximum_site_disjoint_ambiguous_pairs=len(
            nx.max_weight_matching(collisions, maxcardinality=True)
        ),
        mass_sum_after_downward_rounding=float(mass.sum()),
        mass_sum_after_upward_rounding=float(upper_mass.sum()),
        certified_minimum_conditional_risk=float(pointwise_floor),
        curves=rows,
        location_list=[dict(flat_instruction=i, qubits=qs) for i, qs, _, _ in retained],
    )


def main(d, length):
    point = zero_buffer(
        load_prepared(point_dir(d, length) / "point"), require_registered_z=False
    )
    sites, logical = channels(point)
    coords = point.circuit.get_detector_coordinates()
    top = max(coords[k][2] for k in point.visible)
    positions = [
        j
        for j, k in enumerate(point.visible)
        if coords[k][2] == top and coords[k][1] <= 2 and coords[k][0] <= 22
    ]
    positions = positions[:16]
    result = bound(point, sites, logical, positions)
    result.update(
        d=d,
        L=length,
        physical_p=0.005,
        buffer=0,
        require_registered_z=False,
        stim=stim.__version__,
        numpy=np.__version__,
        circuit_sha256=hashlib.sha256(circuit_text(point.circuit).encode()).hexdigest(),
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    name = "strip.json" if (d, length) == (11, 4) else f"d{d}_L{length}.json"
    (REPORT / name).write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "location_list"}, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=11)
    parser.add_argument("--length", type=int, default=4)
    args = parser.parse_args()
    main(args.d, args.length)
