"""Verify a single-fault ambiguity using forward propagation on the noiseless circuit."""
import json
from collections import defaultdict
import numpy as np
import stim
from buffer0_data import DEST
from data import POINTS,point_dir,load_prepared
from cascade_postselection.window_endpoint import zero_buffer
from buffer0_figures import OUTPUT


def physical_alternative(c,location):
    step = location.stack_frames[0].instruction_offset
    q = [a.gate_target.value for a in location.instruction_targets.targets_in_range]
    paulis = [a.gate_target for a in location.flipped_pauli_product]
    codes = {t.value:1 if t.is_x_target else 2 if t.is_y_target else 3 for t in paulis}
    gate = location.instruction_targets.gate
    args = location.instruction_targets.args
    if gate.startswith('PAULI_CHANNEL'):
        index = 0
        for t in q:
            index = 4*index+codes.get(t,0)
        prob = args[index-1]
        identity = 1-sum(args)
    else:
        prob = args[0] / {'X_ERROR':1,'DEPOLARIZE1':3,'DEPOLARIZE2':15}[gate]
        identity = 1-args[0]
    ideal = c[:step].without_noise()
    ideal.append('E',paulis,1.)
    ideal += c[step+1:].without_noise()
    det,obs = ideal.compile_detector_sampler(seed=129).sample(1,separate_observables=True)
    return dict(instruction=step,tick=location.tick_offset,gate=gate,qubits=q,
                pauli=' '.join('IXYZ'[codes[k]]+str(k) for k in codes),
                probability=prob,identity_probability=identity,
                detectors=np.flatnonzero(det[0]).tolist(),observable=int(obs[0,0]))


def witness(d,L):
    c = zero_buffer(load_prepared(point_dir(d,L)/'point')).circuit
    visible = set(json.loads((point_dir(d,L)/'point/point.json').read_text())['visible_detectors'])
    groups = defaultdict(dict)
    for op in c.detector_error_model(approximate_disjoint_errors=True).flattened():
        if op.type=='error':
            terms = op.targets_copy()
            v = tuple(t.val for t in terms if t.is_relative_detector_id() and t.val in visible)
            groups[v][any(t.is_logical_observable_id() for t in terms)] = op
    for v,both in groups.items():
        if not v or len(both)!=2:
            continue
        filt = stim.DetectorErrorModel('\n'.join(str(x) for x in both.values()))
        pair = [physical_alternative(c,e.circuit_error_locations[0])
                for e in c.explain_detector_error_model_errors(dem_filter=filt,reduce_to_one_representative_error=True)]
        a,b = pair
        if a['instruction']==b['instruction']:
            continue
        assert all(sorted(set(x['detectors']) & visible)==list(v) for x in pair)
        assert {a['observable'],b['observable']}=={0,1}
        return dict(d=d,L=L,visible_signature=v,alternatives=pair,
                    visible_unconditional_LER_lower_bound=min(a['probability']*b['identity_probability'],
                                                              b['probability']*a['identity_probability']))
    raise RuntimeError('no verified ambiguity found')


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows = [witness(d,L) for d,L in POINTS]
    (OUTPUT/'single_fault_witnesses.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['d'],r['L'],r['visible_unconditional_LER_lower_bound']) for r in rows])
