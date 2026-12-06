"""Distance-specific Joint baselines, frozen historical model, and transfer experiment."""
import argparse
import json
import resource
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from data import ARCHIVE, OUT, POINTS, point_dir, save, load_prepared
from cascade_decoder.open_window import HybridConfig, JointVirtualResidualCNN, load_checkpoint
from cascade_decoder.open_window.inputs import SurfaceWindow
from cascade_decoder.open_window.training import risk_loss

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


class Rows:
    def __init__(self,d,L,splits):
        dest=point_dir(d,L)
        self.point=p=load_prepared(dest/"point")
        self.window=SurfaceWindow(p.circuit.get_detector_coordinates(),p.visible,p.hidden,distance=d,rounds=L,p=.005)
        arrays={}
        for split in splits:
            with np.load(dest/f"{split}.npz") as raw, np.load(dest/f"{split}_features.npz") as feat:
                for key in ("packed","weight","y"):
                    arrays.setdefault(key,[]).append(raw[key])
                for key in ("root","X","mismatch"):
                    arrays.setdefault(key,[]).append(feat[key])
        for key,values in arrays.items():
            setattr(self,key,np.concatenate(values))
        self.group=[np.flatnonzero(self.y==i) for i in (0,1)]

    def inputs(self, idx):
        p=self.point
        vis=np.unpackbits(self.packed[idx],axis=1,bitorder="little",count=p.circuit.num_detectors)[:,p.visible]
        root=np.unpackbits(self.root[idx],axis=1,bitorder="little",count=len(p.hidden))
        return tuple(torch.from_numpy(arr) for arr in
                     (self.window.tokens(vis),self.window.context(len(vis),virtual_gap=self.X[idx,0],
                      root_weight=self.X[idx,1],virtual_hidden=root)))


def virtual_fit(rows):
    x=rows.X[:,0].astype(float)
    y,w=rows.y,rows.weight/rows.weight.sum()
    def fun(b):
        z=b[0]-b[1]*x
        diff=w*(expit(z)-y)
        return np.sum(w*(np.logaddexp(0,z)-y*z)),np.array([sum(diff),-np.dot(diff,x)])
    ans=minimize(fun,[-2,.32],jac=True,method="L-BFGS-B",bounds=[(-15,4),(.01,2)],tol=1e-12)
    return dict(intercept=float(ans.x[0]),slope=float(ans.x[1]))


def transfer(model,d):
    old,_=load_checkpoint(ARCHIVE/"d11_joint32/model.pt")
    state=model.state_dict()
    source=old.state_dict()
    for key in state:
        if key.startswith("prior_") or key in ("backbone.logical_mask","backbone.hidden_coords"):
            continue
        if key=="backbone.temporal_projection.weight":
            w=state[key].zero_()
            for j in range(2):
                w[:,j*d+d-11:(j+1)*d]=source[key][:,j*11:(j+1)*11]
            w[:,2*d:]=source[key][:,22:]
        else:
            state[key].copy_(source[key])
    model.load_state_dict(state)


def train(d,kind,splits,steps):
    seed=1205310+d
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    data={L:Rows(d,L,splits) for dd,L in POINTS if dd==d}
    priors={L:virtual_fit(r) for L,r in data.items()}
    coords=next(iter(data.values())).window.hidden_coords
    model=JointVirtualResidualCNN(HybridConfig(distance=d,max_rounds=d,hidden_bits=len(coords)),
                                  hidden_coords=coords,initial_fits=priors)
    if kind=="transfer":
        transfer(model,d)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003 if kind=="transfer" else .001)
    losses=[]
    for step in range(steps):
        rows=data[rng.choice(list(data))]
        groups=[rng.choice(g,size=24,replace=True) for g in rows.group]
        idx=np.concatenate(groups)
        importance=np.concatenate([rows.weight[group]*(len(pop)/len(group))
                                   for pop,group in zip(rows.group,groups)])
        outputs=model(*rows.inputs(idx))
        loss=risk_loss(outputs,torch.from_numpy(rows.y[idx]),torch.from_numpy(importance.astype(np.float32)),
                       mismatch=torch.from_numpy(rows.mismatch[idx]))
        loss=loss+1e-5*outputs["residual_logit"].square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        losses.append(float(loss.detach()))
    ckpt=dict(config=model.configuration(),architecture="joint_virtual_residual",hidden_coords=coords.tolist(),
              state_dict=model.state_dict(),steps=steps,seed=seed)
    torch.save(ckpt,OUT/f"{kind}_d{d}.pt")
    print("train",kind,d,steps,priors,np.mean(losses[-50:]),flush=True)


def score(d,split,length=None):
    models={k:load_checkpoint(OUT/f"{k}_d{d}.pt")[0] for k in ("joint","transfer")}
    if d==11:
        models["frozen"]=load_checkpoint(ARCHIVE/"d11_joint32/model.pt")[0]
    for dd,L in POINTS:
        if dd!=d or (length is not None and length!=L):
            continue
        dest=point_dir(d,L)
        rows=Rows(d,L,[split])
        values={key:[] for key in models}
        with torch.inference_mode():
            for i in range(0,len(rows.y),64):
                tokens,ctx=rows.inputs(np.arange(i,min(i+64,len(rows.y))))
                for key, model in models.items():
                    values[key].append(model(tokens,ctx)["risk_logit"].numpy())
        save(dest/f"{split}_cnn.npz",**{key:np.concatenate(v) for key,v in values.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("d",type=int)
    parser.add_argument("action",choices=("train","score"))
    parser.add_argument("splits",nargs="+")
    args=parser.parse_args()
    start=time.monotonic()
    if args.action=="train":
        train(args.d,"joint",args.splits,700)
        train(args.d,"transfer",args.splits,350)
    else:
        for split in args.splits:
            score(args.d,split)
    print("seconds", round(time.monotonic()-start,1),"maxRSS_KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
