"""Paired comparison with the separately fitted historical-objective baseline."""
import json
import numpy as np
from data import OUT,POINTS,point_dir
from evaluate import resample,ratio,ci
from metrics import Policy,GRID,area
from select_model import write_csv


def run():
    chosen=json.loads((OUT/"freeze.json").read_text())["winner"]
    rows=[]
    for d,L in POINTS:
        dest=point_dir(d,L)
        labels,weights,scores=[],[],[]
        strata=[]
        offset=0
        for s in ("audit","confirm"):
            with np.load(dest/f"{s}_balanced.npz") as f, np.load(dest/f"{s}.npz") as raw:
                scores.append(f["z"])
                y=raw["y"].astype(bool)
                labels.append(y)
                weights.append(raw["weight"])
                strata.append((offset+np.flatnonzero(y),offset+np.flatnonzero(~y),int(raw["shots"])))
                offset+=len(y)
        w,y=map(np.concatenate,(weights,labels))
        p=Policy(np.concatenate(scores))
        risk,counts,*_=p.ranked(w,w*y)
        with np.load(dest/"cal_balanced.npz") as f,np.load(dest/"cal.npz") as r:
            _,_,cut,tie=Policy(f["z"]).ranked(r["weight"],r["y"]*r["weight"])
        coverage,frisk,fc=p.frozen(cut,tie,w,w*y)
        rng=np.random.default_rng([1205650,d,L])
        with np.load(dest/"bootstrap.npz") as f:
            comp=f[chosen]
        boot=np.empty(len(comp))
        bw=np.empty_like(w)
        for b in range(len(boot)):
            resample(strata,rng,bw)
            rb=p.ranked(bw,bw*y)[0]
            boot[b]=rb[3]
        delta=comp[:,0]-boot
        rat=ratio(comp[:,0],boot)
        for j,a in enumerate(GRID):
            rows.append(dict(d=d,L=L,coverage=a,risk=risk[j],accepted_failures=counts[j],
                frozen_coverage=coverage[j],frozen_risk=frisk[j],frozen_failures=fc[j],
                nAURC=area(risk,np.average(y,weights=w)),candidate_vs_balanced_delta_low95=ci(delta,.025) if j==3 else "",
                candidate_vs_balanced_delta_high95=ci(delta,.975) if j==3 else "",
                candidate_vs_balanced_ratio_low95=ci(rat,.025) if j==3 else "",
                candidate_vs_balanced_ratio_high95=ci(rat,.975) if j==3 else ""))
    write_csv(OUT/"joint_balanced_comparison.csv",rows)


if __name__=="__main__":
    run()
