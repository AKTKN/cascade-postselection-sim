"""Validation ablation using hidden-only physical DEM mechanisms on a virtual completion."""
from hashlib import blake2b
import numpy as np
import stim
from data import point_dir,POINTS,load_prepared,save
from features import Margins,weights
from metrics import summaries


def trial(d,L):
    dest=point_dir(d,L)
    p=load_prepared(dest/"point")
    ids={int(v):i for i,v in enumerate(p.hidden)}
    dem=stim.DetectorErrorModel()
    for op in p.raw_dem.flattened():
        if op.type!="error":
            continue
        ts=op.targets_copy()
        if any(t.is_relative_detector_id() and t.val not in ids for t in ts):
            continue
        dem.append("error",op.args_copy(),[stim.target_relative_detector_id(ids[t.val]) if t.is_relative_detector_id() else t for t in ts])
    for j in range(len(ids)):
        dem.append("detector",[],[stim.target_relative_detector_id(j)])
    dem.append("logical_observable",[],[stim.target_logical_observable_id(0)])
    bank,obs,_=dem.compile_sampler(seed=1205777+d*100+L).sample(4096)
    graph=Margins(p,d,L).original
    with np.load(dest/"select.npz") as a,np.load(dest/"select_features.npz") as b:
        bits,y,w=a["packed"],a["y"],a["weight"]
        roots=b["root"]
    with np.load(dest/"select_initial_multi.npz") as f:
        multi=f["z"]
    samples=12
    outputs=[]
    for i in range(0,len(bits),16):
        full=np.unpackbits(bits[i:i+16],axis=1,bitorder="little",count=p.circuit.num_detectors)
        vis=full[:,p.visible].copy()
        full[:]=0
        full[:,p.visible]=vis
        base=np.unpackbits(roots[i:i+16],axis=1,bitorder="little",count=len(ids))
        full[:,p.hidden]=base
        c0=weights(graph,full)
        offsets=[int.from_bytes(blake2b(row.tobytes(),digest_size=4).digest(),"little") for row in np.packbits(vis,axis=1)]
        ix=(np.array(offsets)[:,None]+np.arange(samples))%len(bank)
        hyp=np.repeat(full,samples,axis=0)
        hyp[:,p.hidden]=(base[:,None,:]^bank[ix]).reshape(-1,len(ids))
        costs=weights(graph,hyp).reshape(-1,samples,2)
        gaps=np.abs(costs[:,:,1]-costs[:,:,0])
        margin=-np.log(np.exp(-.4*gaps).mean(axis=1))/.4
        flip=(costs.argmin(2)^obs[ix,0])!=c0.argmin(1)[:,None]
        outputs.append(np.column_stack([margin,gaps.mean(1),flip.mean(1)]))
    features=np.concatenate(outputs)
    test={"multi":multi,"suffix":-.4*features[:,0],"mix":.75*multi-.25*.4*features[:,0],
          "flip_mix":.9*multi+.1*np.log(.005+features[:,2])}
    save(dest/"select_suffix_trial.npz",features=features)
    print(d,L,summaries(test,w,y),flush=True)


if __name__=="__main__":
    for idx in (0,2,3,8):
        trial(*POINTS[idx])
