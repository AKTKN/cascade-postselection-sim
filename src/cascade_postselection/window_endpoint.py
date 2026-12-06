"""Zero-buffer endpoint for a rotated Z-memory window with immediate ideal readout."""
from collections import Counter
from dataclasses import dataclass
from itertools import product

import stim


@dataclass(frozen=True)
class WindowPoint:
    circuit: stim.Circuit
    matching_dem: stim.DetectorErrorModel
    visible: tuple
    hidden: tuple
    audit: dict


def circuit_text(circuit):
    """Serialize flattened channels with enough digits to reproduce their probabilities."""
    lines = []
    for op in circuit:
        line = str(op)
        if op.name.startswith("PAULI_CHANNEL_"):
            args = ",".join(repr(p) for p in op.gate_args_copy())
            line = f"{op.name}({args})" + line[line.index(")")+1:]
        lines.append(line)
    text = "\n".join(lines) + "\n"
    if stim.Circuit(text) != circuit:
        raise ValueError("physical circuit failed exact round trip")
    return text


def matching_dem(point):
    if isinstance(point, WindowPoint):
        return point.matching_dem
    return point.circuit.detector_error_model(decompose_errors=True)


def _project_local(pauli, masks):
    # Project X and Z components separately. A correlated gate fault can have
    # a visible ancilla part and a data part entirely beyond the decision cut.
    if pauli == 2:
        x, z = bool(masks[1]), bool(masks[3])
        return 2 if x and z and masks[2] else 1 if x and not z else 3 if z and not x else 0
    return pauli if masks[pauli] else 0


def zero_buffer(point, *, require_registered_z=False):
    """Project terminal noise at its physical gate.

    The default keeps each branch's visible signature. The stricter control folds
    branches with any residual final Z-check discrepancy into identity as well.
    """
    if point.receipt['terminal_protocol'] != 'ideal_terminal_z_diagnostic_v1':
        raise ValueError('requires the noiseless terminal Z preparation')
    if point.receipt['terminal_measurements'] != point.receipt['decision_measurements']:
        raise ValueError('decision must immediately precede the destructive measurement')
    ops = list(point.circuit.flattened())
    rounds = [i for i, op in enumerate(ops) if op.name == 'MR']
    if not rounds:
        raise ValueError('missing extraction measurement')
    start = rounds[-2] + 1 if len(rounds) > 1 else 0
    final = max(i for i, op in enumerate(ops) if op.num_measurements)
    if ops[final].name != 'M' or ops[final].gate_args_copy():
        raise ValueError('expected noiseless destructive Z readout')
    last = {}
    marked = stim.Circuit()
    for i, op in enumerate(ops):
        if start <= i < final and stim.gate_data(op.name).is_noisy_gate and not op.num_measurements:
            if op.name not in ('X_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2'):
                raise ValueError(f'unexpected terminal noise {op.name}')
            last[i] = marked.num_ticks
            marked.append('TICK')
        marked.append(op)
    tracked = point.visible + point.hidden if require_registered_z else point.visible
    visible_ids = set(point.visible)
    regions = marked.detecting_regions(targets=[stim.target_relative_detector_id(d) for d in tracked],
                                       ticks=list(last.values()))
    result = stim.Circuit()
    counts = Counter()
    for i, op in enumerate(ops):
        if i not in last:
            result.append(op)
            continue
        masks = [[0]*4 for _ in range(marked.num_qubits)]
        end_masks = [[0]*4 for _ in range(marked.num_qubits)] if require_registered_z else None
        for detector, times in regions.items():
            sensitivity = times.get(last[i])
            if sensitivity is None:
                continue
            table = masks if detector.val in visible_ids else end_masks
            bit = 1 << detector.val
            for q in sensitivity.pauli_indices():
                for noise in (1, 2, 3):
                    if noise != sensitivity[q]:
                        table[q][noise] |= bit
        width = 2 if op.name == 'DEPOLARIZE2' else 1
        group = list(product(range(4), repeat=width))[1:]
        errors = [(1,)] if op.name == 'X_ERROR' else group
        rate, = op.gate_args_copy()
        qubits = [t.value for t in op.targets_copy()]
        for k in range(0, len(qubits), width):
            qs = qubits[k:k+width]
            dist = Counter()
            unchanged = True
            for error in errors:
                kept = tuple(_project_local(e, masks[q]) for q, e in zip(qs, error))
                signature = masks[qs[0]][error[0]]
                seen = masks[qs[0]][kept[0]]
                if width == 2:
                    signature ^= masks[qs[1]][error[1]]
                    seen ^= masks[qs[1]][kept[1]]
                assert seen == signature
                hidden = 0
                if require_registered_z:
                    for q, e in zip(qs,kept):
                        hidden ^= end_masks[q][e]
                    if hidden:
                        counts['unregistered_z_removed'] += 1
                if not signature or hidden:
                    kept = (0,)*width
                unchanged &= kept == error
                counts['unchanged' if kept == error else 'projected' if any(kept) else 'to_identity'] += 1
                dist[kept] += 1
            if unchanged:
                result.append(op.name, qs, rate)
            elif any(any(e) for e in dist):
                result.append(f'PAULI_CHANNEL_{width}', qs,
                              [dist[e]*rate/len(errors) for e in group])
    # Only the matching graph approximates disjoint alternatives. Physical
    # shots are always drawn from the exact mutually exclusive circuit channels.
    dem = result.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    return WindowPoint(result, dem, point.visible, point.hidden, dict(counts))
