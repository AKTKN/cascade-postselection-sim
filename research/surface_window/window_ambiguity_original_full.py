"""Condition on sampled visible boundary stripes to integrate all 64 hidden completions."""

import json
import resource
from types import SimpleNamespace
import numpy as np
import pymatching
import stim
from data import point_dir, load_prepared
from window_ambiguity import REPORT, channels, locations
from window_ambiguity_original import lower

OUTER = 32768
SEEDS = (8401901, 8401902)
GRID = np.geomspace(1e-9, 1e-3, 13)


def setup():
    source = load_prepared(point_dir(11, 4) / "point")
    circuit = source.circuit.flattened()
    n = circuit.num_detectors
    sites, logical = channels(SimpleNamespace(circuit=circuit, visible=tuple(range(n))))
    coord = circuit.get_detector_coordinates()
    vis = [k for k in source.visible if coord[k][2] == 3 and coord[k][1] <= 2]
    hid = [k for k in source.hidden if coord[k][1] <= 2]
    bits = vis + hid
    allowed = logical | sum(1 << k for k in bits)
    sites = [s for s in sites if all(k & ~allowed == 0 for k in s[2])]
    kept = {(i, q) for i, q, dist, sigs in sites}
    kept_steps = {i for i, q in kept}
    bulk = stim.Circuit()
    strip = stim.Circuit()
    for i, op in enumerate(circuit):
        if i in kept_steps:
            targets = {False: [], True: []}
            for qs, _ in locations(op):
                targets[(i, qs) in kept].extend(qs)
            if targets[True]:
                strip.append(op.name, targets[True], op.gate_args_copy())
            if targets[False]:
                bulk.append(op.name, targets[False], op.gate_args_copy())
        else:
            bulk.append(op)
            step = stim.Circuit()
            step.append(op)
            strip += step.without_noise()
    group = []
    rows = {}
    for i, qs, dist, sigs in sites:
        table = {}
        for word, p in dist.items():
            sig = sum(1 << j for j, k in enumerate(bits) if (word >> k) & 1)
            label = int(bool(word & logical))
            table[sig] = table.get(sig, 0) + p
            row = sig
            while row:
                pivot = row.bit_length() - 1
                if pivot not in rows:
                    rows[pivot] = (row, label)
                    break
                old, rhs = rows[pivot]
                row ^= old
                label ^= rhs
            if not row and label:
                raise ValueError("independent observable degree of freedom")
        group.append(table)
    relationship = 0
    for pivot, (row, rhs) in sorted(rows.items()):
        relationship |= (rhs ^ ((row & relationship).bit_count() % 2)) << pivot
    assert len(rows) == len(bits) and len(vis) == 16 and len(hid) == 6
    return source, vis, hid, bulk, strip, group, relationship


def convolve(group, width, up):
    # All 2^22 hidden-visible masses are enumerated. Limit index work arrays.
    a = np.arange(1 << width, dtype=np.uint32)
    prob = np.zeros(len(a))
    prob[0] = 1.0
    direction = np.inf if up else 0.0
    for dist in group:
        nxt = np.zeros_like(prob)
        for sig, frac in dist.items():
            p = np.nextafter(float(frac), direction)
            for start in range(0, len(a), 65536):
                sub = slice(start, min(start + 65536, len(a)))
                ix = a[sub] ^ ((len(a) - 1) & sig)
                val = np.nextafter(prob[ix] * p, direction)
                nxt[sub] = np.nextafter(nxt[sub] + val, direction)
        prob = nxt
    return prob


def main():
    src, vis, hid, bulk, strip, group, mask = setup()
    p_lo = convolve(group, 22, False).reshape(1 << len(hid), 1 << len(vis)).T
    p_v_hi = convolve(group, 16, True)
    print("interval mass", p_lo.sum(), p_v_hi.sum(), flush=True)
    native = pymatching.Matching.from_detector_error_model(
        src.circuit.detector_error_model(decompose_errors=True)
    )
    a = bulk.compile_detector_sampler(seed=SEEDS[0])
    b = strip.compile_detector_sampler(seed=SEEDS[1])
    hv = np.arange(1 << len(hid), dtype=np.uint32)
    hxor = np.zeros((len(hv), (src.circuit.num_detectors + 7) // 8), np.uint8)
    for j, k in enumerate(hid):
        hxor[:, k // 8] |= (((hv >> j) & 1) << (k % 8)).astype(np.uint8)
    o_h = np.array(
        [((int(x) << len(vis)) & mask).bit_count() % 2 for x in hv], np.uint8
    )
    o_v = np.array([(x & mask).bit_count() % 2 for x in range(1 << len(vis))], np.uint8)
    phases = []
    for start in range(0, OUTER, 32):
        det, o = a.sample(32, separate_observables=True, bit_packed=True)
        strip_bits, strip_obs = b.sample(32, separate_observables=True)
        ss = (
            strip_bits[:, vis].astype(np.uint32)
            @ (1 << np.arange(len(vis), dtype=np.uint32))
        ).astype(int)
        hh = (
            strip_bits[:, hid].astype(np.uint32)
            @ (1 << np.arange(len(hid), dtype=np.uint32))
        ).astype(int)
        np.testing.assert_array_equal(strip_obs[:, 0], o_v[ss] ^ o_h[hh])
        any_other = strip_bits.copy()
        any_other[:, vis + hid] = 0
        assert not any_other.any()
        strip_bits[:, hid] = 0
        delta = det ^ np.packbits(strip_bits, axis=1, bitorder="little")
        full = (delta[:, None, :] ^ hxor).reshape(-1, delta.shape[1])
        pred = native.decode_batch(full, bit_packed_shots=True).reshape(len(delta), -1)
        assert pred.shape[1] == len(hxor)
        fail = pred ^ o[:, 0, None] ^ o_v[ss, None] ^ o_h
        # Each inner sum has 64 nonnegative terms.
        q = (p_lo[ss] * fail).sum(axis=1) / p_v_hi[ss] * (1 - 1e-12)
        phases.append(q)
    q = np.concatenate(phases)
    mean = np.minimum(q[:, None] / GRID, 1.0).mean(axis=0) * (1 - 1e-10)
    lower_mean = np.array([lower(OUTER, value, 0.01 / len(GRID)) for value in mean])
    rows = []
    for alpha in (0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
        curve = GRID * (lower_mean - (1 - alpha)) / alpha
        pilot = GRID * (mean - (1 - alpha)) / alpha
        j = curve.argmax()
        rows.append(
            dict(
                coverage=alpha,
                lower99=max(0.0, float(curve[j])),
                empirical=max(0.0, float(pilot.max())),
                threshold=float(GRID[j]),
            )
        )
    receipt = dict(
        d=11,
        L=4,
        original=True,
        target="native closed prediction XOR physical observable",
        geometry="final layer and terminal closed detectors with y<=2",
        visible=vis,
        hidden=hid,
        physical_sites=len(group),
        joint_states=p_lo.size,
        inner_states_per_outer=len(hv),
        q_quantiles=np.quantile(q, [0, 0.5, 0.8, 0.9, 0.99, 1]).tolist(),
        zero_q=int(np.sum(q == 0)),
        outer=OUTER,
        seeds=SEEDS,
        grid=GRID.tolist(),
        clipped_means=mean.tolist(),
        lower_means=lower_mean.tolist(),
        curves=rows,
        source_sha256=src.receipt["circuit_sha256"],
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (REPORT / "original_full_strip.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
