"""Physical endpoint regression, independent of Stim's sensitivity-region projection."""
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from cascade_postselection.catalog_source import IDEAL_Z, terminal_z
from cascade_postselection.circuits import measurement_map
from cascade_postselection.window_endpoint import zero_buffer


def _source(rounds):
    noisy = stim.Circuit.generated("surface_code:rotated_memory_z",distance=3,rounds=rounds,
        after_clifford_depolarization=.005,before_round_data_depolarization=.005,
        after_reset_flip_probability=.005,before_measure_flip_probability=.005)
    c, cut, _ = terminal_z(noisy,.005)
    visible = measurement_map(c).visible(cut)
    return SimpleNamespace(circuit=c,visible=visible,hidden=tuple(sorted(set(range(c.num_detectors))-set(visible))),
        receipt=dict(terminal_protocol=IDEAL_Z,terminal_measurements=cut,decision_measurements=cut))


def _fault_signatures(c, visible):
    # Insert each branch as a deterministic Pauli-frame fault; the rest of the
    # circuit is noiseless. This uses forward propagation from physical gates.
    ops = list(c.flattened())
    counts = Counter()
    silent_flip = False
    paulis = (None,stim.target_x,stim.target_y,stim.target_z)
    noise_names = {'X_ERROR','DEPOLARIZE1','DEPOLARIZE2','PAULI_CHANNEL_1','PAULI_CHANNEL_2'}
    noiseless = stim.Circuit()
    for i,op in enumerate(ops):
        if op.name not in noise_names:
            noiseless.append(op)
            continue
        args = op.gate_args_copy()
        width = 2 if op.name in ('DEPOLARIZE2','PAULI_CHANNEL_2') else 1
        group = [(1,)] if op.name=='X_ERROR' else list(product(range(4),repeat=width))[1:]
        rates = args if op.name.startswith('PAULI') else [args[0]/len(group)]*len(group)
        suffix = stim.Circuit()
        for other in ops[i+1:]:
            if other.name not in noise_names:
                suffix.append(other)
        qubits = [q.value for q in op.targets_copy()]
        for offset in range(0,len(qubits),width):
            for alt,rate in zip(group,rates):
                if not rate:
                    continue
                fault = noiseless.copy()
                fault.append('E',[paulis[a](q) for q,a in zip(qubits[offset:offset+width],alt) if a],1.)
                det,obs = (fault+suffix).compile_detector_sampler(seed=31).sample(1,separate_observables=True)
                sig = tuple(det[0,visible].nonzero()[0])
                if sig:
                    counts[sig] += rate
                elif obs[0,0]:
                    silent_flip = True
    return counts,silent_flip


@pytest.mark.parametrize('rounds',[1,3])
def test_endpoint(rounds):
    source = _source(rounds)
    new = zero_buffer(source)
    assert new.circuit.without_noise()==source.circuit.without_noise()
    before,old_silent = _fault_signatures(source.circuit,source.visible)
    after,new_silent = _fault_signatures(new.circuit,new.visible)
    assert old_silent and not new_silent
    assert before.keys() == after.keys()
    np.testing.assert_allclose([before[k] for k in before],[after[k] for k in before],atol=1e-12)
    if rounds>1:
        def prefix(c):
            ops = list(c.flattened())
            previous = [i for i,o in enumerate(ops) if o.name=='MR'][-2]
            return ops[:previous+1]
        assert prefix(new.circuit)==prefix(source.circuit)


def test_registered_z_control():
    from cascade_postselection.window_endpoint import circuit_text
    source = _source(3)
    strict = zero_buffer(source,require_registered_z=True)
    assert strict.circuit == stim.Circuit(circuit_text(strict.circuit))
    hidden = set(strict.hidden)
    for op in strict.matching_dem.flattened():
        if op.type == "error":
            assert not any(t.is_relative_detector_id() and t.val in hidden for t in op.targets_copy())
    assert len(strict.matching_dem.shortest_graphlike_error()) == 3
    assert strict.audit["unchanged"] > 0 and strict.audit["unregistered_z_removed"] > 0
