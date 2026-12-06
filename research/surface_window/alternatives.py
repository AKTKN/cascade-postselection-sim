"""Alternate open completions and correlated class-cost features of visible syndromes."""
import argparse
import resource
import time
import numpy as np
from cascade_postselection.window_endpoint import matching_dem
import pymatching
import stim
from data import POINTS, point_dir, save, load_prepared
from features import Margins, weights


class Alternatives:
    def __init__(self, m):
        p = m.point
        n = p.circuit.num_detectors
        dem = matching_dem(p)
        transformed = stim.DetectorErrorModel()
        for op in dem.flattened():
            if op.type == "error":
                transformed.append("error", op.args_copy(), [stim.target_relative_detector_id(n)
                    if t.is_logical_observable_id() else t for t in op.targets_copy()])
            elif op.type == "detector":
                transformed.append(op)
        transformed.append("detector", [], [stim.target_relative_detector_id(n)])
        self.corr = pymatching.Matching.from_detector_error_model(transformed, enable_correlations=True)
        self.roots = []
        self.m = m
        # Shared random edge field per hypothesis, independent of shot, split and outcomes.
        coords = p.circuit.get_detector_coordinates()
        for k, scale in enumerate((0.20,0.40,0.65)):
            rng=np.random.default_rng([1205412,m.d,m.L,k])
            root = pymatching.Matching()
            for i,j,e in m.root.edges():
                ts=[coords[v][2] for v in (i,j) if v is not None and v<n]
                sigma=scale if max(ts, default=0)>=m.L-2 else scale/3
                w=e["weight"]*np.exp(sigma*rng.normal()-.5*sigma**2)
                if j is None:
                    root.add_boundary_edge(i,weight=w,fault_ids=e["fault_ids"])
                else:
                    root.add_edge(i,j,weight=w,fault_ids=e["fault_ids"])
            root.ensure_num_fault_ids(len(p.hidden)+1)
            root.set_boundary_nodes(set(m.root.boundary))
            self.roots.append(root)

    def online(self, vis, h0):
        p=self.m.point
        n=p.circuit.num_detectors
        inputs=np.zeros((len(vis), n+1),np.uint8)
        inputs[:,p.visible]=vis
        full=inputs[:,:-1].copy()
        full[:,p.hidden]=h0
        batch=np.repeat(np.column_stack([full,np.zeros(len(full),np.uint8)]),2,axis=0)
        batch[1::2,-1]=1
        wc=self.corr.decode_batch(batch,return_weights=True,enable_correlations=True)[1].reshape(-1,2)
        values=[abs(wc[:,1]-wc[:,0])]
        mins=[]
        for root in self.roots:
            h=root.decode_batch(inputs)[:,1:]
            full[:,p.hidden]=h
            c=weights(self.m.original,full)
            mins.append(np.min(c,axis=1))
            values.extend([abs(c[:,0]-c[:,1]),(h!=h0).sum(1)])
        return np.column_stack(values+mins).astype(np.float32)


def run(index,splits):
    d,L=POINTS[index]
    dest=point_dir(d,L)
    p=load_prepared(dest/"point")
    model=Alternatives(Margins(p,d,L))
    for split in splits:
        path=dest/f"{split}_alt.npz"
        if path.exists():
            continue
        start=time.monotonic()
        with np.load(dest/f"{split}.npz") as data, np.load(dest/f"{split}_features.npz") as feat:
            packed,root=data["packed"],feat["root"]
        chunks=[]
        for j in range(0,len(packed),64):
            vis=np.unpackbits(packed[j:j+64],axis=1,bitorder="little",count=p.circuit.num_detectors)[:,p.visible]
            h=np.unpackbits(root[j:j+64],axis=1,bitorder="little",count=len(p.hidden))
            chunks.append(model.online(vis,h))
        save(path,alt=np.concatenate(chunks))
        print(d,L,split,len(packed),round(time.monotonic()-start,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int)
    parser.add_argument("splits",nargs="+")
    args=parser.parse_args()
    run(args.index,args.splits)
