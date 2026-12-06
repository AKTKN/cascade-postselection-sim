"""Resolve where the competing virtual correction differs from the winning correction."""
import argparse
import time
import numpy as np
from cascade_postselection.window_endpoint import matching_dem
from data import point_dir, POINTS, OUT, save, load_prepared
from cascade_postselection.surface_gap import SurfaceGap


class Wall:
    def __init__(self,p,d,L):
        self.p=p
        self.g=SurfaceGap(matching_dem(p),p.visible,p.hidden)
        n=p.circuit.num_detectors
        coords=p.circuit.get_detector_coordinates()
        edge_info=np.zeros((len(self.g.weights),5))
        for i,j,e in self.g.full.edges():
            eid,=e["fault_ids"]
            endpoints=[coords[v][:3] for v in (i,j) if v is not None and v<n]
            a=np.array(endpoints)
            edge_info[eid]=(max(a[:,2]),min(a[:,2]),a[:,0].mean(),a[:,1].mean(),len(a))
        t,t0,x,y,size=edge_info.T
        masks=[np.ones(len(t),bool),t==L,t>=L-1,t>=L-2,t>=L-3,t<L/2,t!=t0,size==1,
               x<=4,x>=2*d-4,y<=4,y>=2*d-4,(t>=L-2)&(size==1)]
        # Build a single dense float32 feature projection per geometry.
        self.proj=np.column_stack(masks).astype(np.float32)
        self.wp=self.g.weights.astype(np.float32)[:,None]*self.proj

    def online(self,vis,h):
        p=self.p
        full=np.zeros((len(vis),p.circuit.num_detectors+1),np.uint8)
        full[:,p.visible]=vis
        full[:,p.hidden]=h
        z=np.repeat(full,2,axis=0)
        z[1::2,-1]=1
        corr,c=self.g.full.decode_batch(z,return_weights=True,bit_packed_predictions=True)
        c=c.reshape(-1,2)
        corr=corr.reshape(len(vis),2,-1)
        idx=np.arange(len(vis))
        best=c.argmin(1)
        difference=corr[:,0]^corr[:,1]
        used=corr[idx,best]&difference
        unpack=lambda bits: np.unpackbits(bits,axis=1,count=len(self.wp),bitorder="little").astype(np.float32)
        wall=unpack(difference)
        cost=wall@self.wp
        contribution=cost-2*(unpack(used)@self.wp)
        assert np.allclose(contribution[:,0],np.abs(c[:,1]-c[:,0]),atol=2e-4)
        return np.column_stack([wall@self.proj,cost,contribution])


def run(idx,splits):
    d,L=POINTS[idx]
    dest=point_dir(d,L)
    p=load_prepared(dest/"point")
    model=Wall(p,d,L)
    for s in splits:
        path=dest/f"{s}_wall.npz"
        if path.exists():
            continue
        start=time.monotonic()
        with np.load(dest/f"{s}.npz") as raw,np.load(dest/f"{s}_features.npz") as f:
            bits,h=raw["packed"],f["root"]
        result=[]
        for i in range(0,len(bits),32):
            vis=np.unpackbits(bits[i:i+32],axis=1,count=p.circuit.num_detectors,bitorder="little")[:,p.visible]
            root=np.unpackbits(h[i:i+32],axis=1,count=len(p.hidden),bitorder="little")
            result.append(model.online(vis,root))
        save(path,wall=np.concatenate(result))
        print(d,L,s,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("idx",type=int)
    parser.add_argument("splits",nargs="+")
    a=parser.parse_args()
    run(a.idx,a.splits)
