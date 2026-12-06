"""Secondary Joint comparator using the archive's balanced failure-odds objective."""
import argparse
import json
import math
import numpy as np
from scipy.special import logit
import torch
from torch.nn import functional as F
from data import OUT,POINTS,point_dir,save
from joint import Rows,virtual_fit,HybridConfig,JointVirtualResidualCNN,load_checkpoint
from metrics import summaries


def predict(model,rows):
    z=[]
    with torch.inference_mode():
        for i in range(0,len(rows.y),64):
            z.append(model(*rows.inputs(np.arange(i,min(i+64,len(rows.y)))))["risk_logit"].numpy())
    return np.concatenate(z)


def run(d):
    lengths=[L for dd,L in POINTS if d==dd]
    train=[Rows(d,L,["train","augment"]) for L in lengths]
    valid=[Rows(d,L,["select"]) for L in lengths]
    seed=85841027+d
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    fits={L:virtual_fit(r) for L,r in zip(lengths,train)}
    geom=train[0].window.hidden_coords
    model=JointVirtualResidualCNN(HybridConfig(distance=d,max_rounds=d,hidden_bits=len(geom)),
        hidden_coords=geom,initial_fits=fits)
    prior=[logit((r.y.sum()+.5)/(r.weight.sum()+1)) for r in train]
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    best=math.inf
    history=[]
    steps=1200
    for step in range(steps):
        j=step%len(train)
        r=train[j]
        ix=np.concatenate([rng.choice(g,48,p=r.weight[g]/r.weight[g].sum()) for g in r.group])
        y=torch.from_numpy(r.y[ix])
        out=model(*r.inputs(ix))
        aux=out["hidden_mismatch_logits"].gather(1,y.long()[:,None]).ravel()
        loss=F.binary_cross_entropy_with_logits(out["risk_logit"]-prior[j],y.float())
        loss=loss+.1*F.binary_cross_entropy_with_logits(aux,torch.from_numpy(r.mismatch[ix]).float())
        loss=loss+1e-5*out["residual_logit"].square().mean()
        optim.param_groups[0]["lr"]=.001*(.1+.45*(1+math.cos(math.pi*step/steps)))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optim.step()
        if (step+1)%400==0:
            model.eval()
            score=np.mean([summaries({"z":predict(model,v)},v.weight,v.y)["z"]["nAURC"] for v in valid])
            history.append(dict(step=step+1,validation_mean_nAURC=float(score)))
            if score<best:
                best=score
                torch.save(dict(architecture="joint_virtual_residual",config=model.configuration(),hidden_coords=geom.tolist(),
                    state_dict=model.state_dict(),seed=seed,steps=step+1),OUT/f"balanced_d{d}.pt")
            model.train()
    (OUT/f"balanced_d{d}.json").write_text(json.dumps(history,indent=2))
    model,_=load_checkpoint(OUT/f"balanced_d{d}.pt")
    for L in lengths:
        for s in ("select","cal","audit","confirm"):
            r=Rows(d,L,[s])
            save(point_dir(d,L)/f"{s}_balanced.npz",z=predict(model,r))
    print(d,history,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=int)
    import fcntl
    d=p.parse_args().d
    with (OUT/f"balanced_d{d}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((point_dir(dd,L)/"confirm_balanced.npz").exists() for dd,L in POINTS if dd==d):
            print(d,"scored")
        else:
            run(d)
