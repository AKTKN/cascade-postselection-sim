"""Continue the distance-specific Joint baseline on the same expanded sample as the booster."""
import argparse
import time
import numpy as np
import torch
from data import OUT, POINTS, point_dir, save
from joint import Rows, virtual_fit, load_checkpoint, risk_loss


def fit(d):
    model,_=load_checkpoint(OUT/f"joint_d{d}.pt")
    model.train()
    data={L:Rows(d,L,["train","augment"]) for dd,L in POINTS if dd==d}
    for L,r in data.items():
        prior=virtual_fit(r)
        model.prior_slope[L]=prior["slope"]
        model.prior_intercept[L]=prior["intercept"]
    seed=1205810+d
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005)
    for step in range(900):
        r=data[rng.choice(list(data))]
        ix=np.concatenate([rng.choice(g,32) for g in r.group])
        w=np.concatenate([r.weight[idx]*len(pop)/len(idx) for pop,idx in zip(r.group,np.split(ix,2))])
        out=model(*r.inputs(ix))
        loss=risk_loss(out,torch.from_numpy(r.y[ix]),torch.from_numpy(w.astype(np.float32)),
                       mismatch=torch.from_numpy(r.mismatch[ix]))+1e-5*out["residual_logit"].square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
    torch.save(dict(config=model.configuration(),architecture="joint_virtual_residual",
               hidden_coords=model.backbone.hidden_coords.tolist(),state_dict=model.state_dict(),
               steps=900,seed=seed),OUT/f"updated_d{d}.pt")


def score(d,splits,length=None):
    model,_=load_checkpoint(OUT/f"updated_d{d}.pt")
    with torch.inference_mode():
        for dd,L in POINTS:
            if dd!=d or (length is not None and length!=L):
                continue
            for split in splits:
                rows=Rows(d,L,[split])
                z=[]
                for i in range(0,len(rows.y),64):
                    z.append(model(*rows.inputs(np.arange(i,min(i+64,len(rows.y)))))["risk_logit"].numpy())
                save(point_dir(d,L)/f"{split}_updated.npz",z=np.concatenate(z))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=int)
    p.add_argument("action",choices=("fit","score"))
    p.add_argument("splits",nargs="*")
    a=p.parse_args()
    start=time.monotonic()
    fit(a.d) if a.action=="fit" else score(a.d,a.splits)
    print(a.d,a.action,round(time.monotonic()-start,1),flush=True)
