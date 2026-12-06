"""Sample physical windows once and retain a bounded stratified sample of paired shots."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import resource
import time

import numpy as np
import pymatching
import stim
from cascade_postselection.window_endpoint import zero_buffer,circuit_text
from data import POINTS, load_prepared, point_dir, save
from features import Margins

DEST = Path("runs/surface-window-buffer0-20261206")


def single_fault_audit(dem, visible):
    groups = defaultdict(set)
    silent_probs = []
    for op in dem.flattened():
        if op.type != "error":
            continue
        terms = op.targets_copy()
        key = tuple(t.val for t in terms if t.is_relative_detector_id() and t.val in visible)
        logical = any(t.is_logical_observable_id() for t in terms)
        groups[key].add(logical)
        if not key and logical:
            silent_probs.append(op.args_copy()[0])
    return dict(silent_flip_signatures=len(silent_probs),
                silent_flip_parity_probability=(1-math.prod(1-2*p for p in silent_probs))/2,
                ambiguous_nonempty_signatures=sum(len(s)==2 for key,s in groups.items() if key))


def collect(d,L,shots,registered_z=False):
    root = DEST/'registered_z' if registered_z else DEST
    dest = root/f"d{d}_L{L}"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"audit.json").exists():
        previous = json.loads((dest/"audit.json").read_text())
        compatible = (previous["d"], previous["L"], previous["shots"], previous.get("require_registered_z",False))
        if compatible != (d,L,shots,registered_z):
            raise ValueError(f"existing run at {dest} has a different configuration")
        if all((dest/name).is_file() for name in ("shots.npz","physical.stim","matching.dem")):
            return
    source = load_prepared(point_dir(d,L)/"point")
    pt = zero_buffer(source,require_registered_z=registered_z)
    visible = set(pt.visible)
    audit_old = single_fault_audit(source.raw_dem,visible)
    raw = pt.circuit.detector_error_model(approximate_disjoint_errors=True)
    audit_new = single_fault_audit(raw,visible)
    if registered_z:
        hidden = set(pt.hidden)
        audit_new["hidden_fault_signatures"] = sum(any(t.is_relative_detector_id() and t.val in hidden
            for t in op.targets_copy()) for op in raw.flattened() if op.type=="error")
        audit_new["graphlike_distance"] = len(pt.matching_dem.shortest_graphlike_error())
        assert audit_new["hidden_fault_signatures"] == audit_new["ambiguous_nonempty_signatures"] == 0
        assert audit_new["graphlike_distance"] == d
    assert audit_new["silent_flip_signatures"] == 0
    physical_text = circuit_text(pt.circuit)
    (dest/"physical.stim").write_text(physical_text)
    (dest/"matching.dem").write_text(str(pt.matching_dem))
    m = Margins(pt,d,L)
    # Same open graph, edge ordering and boundaries; only retain its logical parity.
    open_graph = pymatching.Matching()
    for i,j,e in m.root.edges():
        kw = dict(weight=e["weight"],fault_ids={0} if 0 in e["fault_ids"] else set())
        if j is None:
            open_graph.add_boundary_edge(i,**kw)
        else:
            open_graph.add_edge(i,j,**kw)
    open_graph.set_boundary_nodes(m.root.boundary)
    closed = pymatching.Matching.from_detector_error_model(pt.matching_dem)
    seed = 29601200 + 100*POINTS.index((d,L)) + 17*registered_z
    rng = np.random.default_rng(seed+1)
    sampler = pt.circuit.compile_detector_sampler(seed=seed)
    n = pt.circuit.num_detectors
    mask = np.zeros(n+1,np.uint8)
    mask[list(pt.visible)] = 1
    mask = np.packbits(mask,bitorder="little")
    counts = np.zeros(4,int)
    reservoirs = [None]*4
    caps = [3000,1500,2500,1500]
    t0 = time.monotonic()
    for offset in range(0,shots,512):
        bits,obs = sampler.sample(min(512,shots-offset),separate_observables=True,bit_packed=True)
        obs = obs[:,0]
        inputs = np.zeros((len(bits),len(mask)),np.uint8)
        inputs[:,:bits.shape[1]] = bits
        inputs &= mask
        a = open_graph.decode_batch(inputs,bit_packed_shots=True)[:,0]
        b = closed.decode_batch(bits,bit_packed_shots=True)[:,0]
        if offset == 0:
            np.testing.assert_array_equal(a,m.root.decode_batch(inputs,bit_packed_shots=True)[:,0])
            first = np.unpackbits(bits[:4],axis=1,count=n,bitorder='little')[:,pt.visible]
            np.testing.assert_array_equal(a[:4],m.ref.virtual(first).logical)
        labels = 2*(a^obs)+(b^obs)
        counts += np.bincount(labels,minlength=4)
        keys = rng.random(len(bits))
        for j in range(4):
            keep = labels==j
            fields = (keys[keep],offset+np.flatnonzero(keep),bits[keep],obs[keep],a[keep],b[keep])
            if reservoirs[j] is not None:
                fields = tuple(np.concatenate([old,new]) for old,new in zip(reservoirs[j],fields))
            if len(fields[0])>caps[j]:
                chosen = np.argpartition(fields[0],caps[j]-1)[:caps[j]]
                fields = tuple(v[chosen] for v in fields)
            reservoirs[j] = fields
    _,ids,bits,obs,a,b = (np.concatenate(f) for f in zip(*reservoirs))
    labels = 2*(a^obs)+(b^obs)
    used = np.bincount(labels,minlength=4)
    idx = np.argsort(ids)
    save(dest/"shots.npz",ids=ids[idx],packed=bits[idx],obs=obs[idx],visible_prediction=a[idx],
         closed_prediction=b[idx],weight=(counts[labels]/used[labels])[idx])
    report = dict(d=d,L=L,p=.005,buffer_rounds=0,require_registered_z=registered_z,shots=shots,seed=seed,control_seed=seed+1,
                  counts=counts.tolist(),retained=used.tolist(),branches=pt.audit,
                  old_faults=audit_old,new_faults=audit_new,physical_sampling="exact Stim circuit",
                  matching_dem_options=dict(decompose_errors=True,approximate_disjoint_errors=True),
                  source_circuit_sha256=source.receipt['circuit_sha256'],
                  circuit_sha256=hashlib.sha256(physical_text.encode()).hexdigest(),
                  matching_dem_sha256=hashlib.sha256(str(pt.matching_dem).encode()).hexdigest(),
                  stim=stim.__version__,pymatching=pymatching.__version__,
                  batch_size=512,seconds=time.monotonic()-t0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (dest/"audit.json").write_text(json.dumps(report,indent=2))
    print(d,L,counts,used,audit_new,round(report['seconds'],1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index",type=int)
    parser.add_argument("--shots",type=int,default=200000)
    parser.add_argument("--registered-z",action="store_true")
    args = parser.parse_args()
    collect(*POINTS[args.index],args.shots,args.registered_z)
