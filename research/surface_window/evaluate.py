"""Evaluate the frozen competition entry. Refit ranking quantiles on each paired resample."""
import argparse
import json
import numpy as np
from scipy.stats import beta
from scipy.optimize import minimize
from scipy.special import expit,logit
from data import OUT, POINTS, ARCHIVE, point_dir
from metrics import Policy, GRID, area
from select_model import scores,write_csv


def ratio(a,b):
    shape=np.broadcast_shapes(np.shape(a),np.shape(b))
    return np.divide(a,b,out=np.full(shape,np.inf),where=np.asarray(b)>0)


def ci(x,q):
    return np.quantile(x,q,method="inverted_cdf")


def resample(strata,rng,w):
    for cases,controls,n in strata:
        f=rng.binomial(n,len(cases)/n)
        for ix,count in ((cases,f),(controls,n-f)):
            nobs=len(ix)
            if nobs:
                w[ix]=np.bincount(rng.integers(0,nobs,nobs),minlength=nobs)*(count/nobs)


def upper_frozen(z,cut,tie,y,rng,N):
    # Simultaneous upper failure-and-accept probability and lower acceptance probability.
    z=np.round(z,6)
    accepted=(z<cut)|((z==cut)&(rng.random(len(z))<tie))
    k=int(np.count_nonzero(accepted&y))
    npos=int(y.sum())
    neg=~y
    nc=int(neg.sum())
    ns=int(np.sum(accepted&neg))
    q=.05/3
    joint_upper=beta.ppf(1-q,k+1,N-k) if k<N else 1.
    pi_upper=beta.ppf(1-q,npos+1,N-npos) if npos<N else 1.
    conditional_lower=beta.ppf(q,ns,nc-ns+1) if ns else 0.
    return k,float(ratio(joint_upper,(1-pi_upper)*conditional_lower))


def point(d,L,tag,winner,B):
    dest=point_dir(d,L)
    split_scores=[]
    labels=[]
    weights=[]
    strata=[]
    offset=0
    for split in ("audit","confirm"):
        split_scores.append(scores(d,L,split,tag))
        with np.load(dest/f"{split}.npz") as f:
            y,w,N=f["y"].astype(bool),f["weight"],int(f["shots"])
            assert y.sum()==int(f["failures"]) and np.isclose(w.sum(),N)
        labels.append(y)
        weights.append(w)
        strata.append((offset+np.flatnonzero(y),offset+np.flatnonzero(~y),N))
        offset+=len(y)
    y=np.concatenate(labels)
    w=np.concatenate(weights)
    ns=int(sum(a[2] for a in strata))
    prior=y.sum()/ns
    z={k:np.concatenate([s[k] for s in split_scores]) for k in split_scores[0]}
    calibrated=scores(d,L,"cal",tag)
    with np.load(dest/"cal.npz") as f:
        yc,wc=f["y"],f["weight"]
    policies={k:Policy(s) for k,s in z.items()}
    curves=[]
    frozen=[]
    stats={}
    calibration=[]
    for k,P in policies.items():
        r,cts,*_=P.ranked(w,y*w)
        _,_,cut,tie=Policy(calibrated[k]).ranked(wc,yc*wc)
        cov,fr,fc=P.frozen(cut,tie,w,y*w)
        kr,upper=upper_frozen(z[k],cut[3],tie[3],y,np.random.default_rng([d,L,1205611]),ns)
        stats[k]=dict(risk=r[3],accepted_errors=cts[3],area=area(r,prior),normalized_risk=r[3]/prior)
        mean=np.average(calibrated[k],weights=wc)
        scale=max(1e-8,np.sqrt(np.average((calibrated[k]-mean)**2,weights=wc)))
        cx=(calibrated[k]-mean)/scale
        wn=wc/wc.sum()
        def obj(theta):
            zz=theta[0]+theta[1]*cx
            err=wn*(expit(zz)-yc)
            return wn@(np.logaddexp(0,zz)-yc*zz),np.array([sum(err),err@cx])
        par=minimize(obj,[logit(np.average(yc,weights=wc)),1],method="L-BFGS-B",
                     jac=True,bounds=[(-35,5),(.00001,35)],tol=1e-12).x
        pred=par[0]+par[1]*(z[k]-mean)/scale
        prob=expit(pred)
        calibration.append(dict(d=d,L=L,method=k,bin="all",nll=np.average(np.logaddexp(0,pred)-y*pred,weights=w),
                brier=np.average((prob-y)**2,weights=w),predicted=np.average(prob,weights=w),observed=prior,
                population_weight=ns,platt_slope=par[1]/scale,platt_intercept=par[0]-par[1]*mean/scale))
        bins=np.minimum(9,(10*(np.cumsum(w[P.order])-.5*w[P.order])/ns).astype(int))
        for dec in range(10):
            ix=P.order[bins==dec]
            calibration.append(dict(d=d,L=L,method=k,bin=dec,nll="",brier="",predicted=np.average(prob[ix],weights=w[ix]),
                    observed=np.average(y[ix],weights=w[ix]),population_weight=w[ix].sum(),platt_slope="",platt_intercept=""))
        for j,a in enumerate(GRID):
            base=dict(d=d,L=L,method=k,coverage=a,shots=ns,failures=int(y.sum()),prior=prior)
            curves.append(dict(**base,risk=r[j],risk_over_prior=r[j]/prior,accepted_failures=cts[j]))
            frozen.append(dict(**base,realized_coverage=cov[j],risk=fr[j],accepted_failures=fc[j],
                               threshold=cut[j],tie_probability=tie[j],integer_tiebroken_cases=kr if j==3 else "",
                               conservative_upper95=upper if j==3 else ""))
    boot_methods=list(dict.fromkeys(["closed","virtual","joint",*(["frozen"] if d==11 else []),winner]))
    boot={k:np.empty((B,2)) for k in boot_methods}
    bw=np.empty_like(w)
    rng=np.random.default_rng([1205650,d,L])
    for b in range(B):
        resample(strata,rng,bw)
        by=bw*y
        for k in boot_methods:
            r,*_=policies[k].ranked(bw,by)
            boot[k][b]=r[3],area(r,by.sum()/ns)
    decisions={}
    for k in (winner,"closed","virtual","frozen" if d==11 else "joint"):
        _,_,cut,tie=policies[k].ranked(w,y*w)
        zz=np.round(z[k],6)
        decisions[k]=np.where(zz<cut[3],1.,np.where(zz==cut[3],tie[3],0.))
    m=decisions[winner]
    c=decisions["closed"]
    mismatch=[]
    for split in ("audit","confirm"):
        with np.load(dest/f"{split}_features.npz") as ft:
            mismatch.append(ft["mismatch"])
    mismatch=np.concatenate(mismatch)
    accepted_f=y*w*m
    diagnosis=dict(d=d,L=L,winner=winner,accepted_failures=sum(accepted_f),
                   candidate_failures_also_accepted_by_closed=np.dot(y*w,np.minimum(m,c)),
                   candidate_failures_rejected_by_closed=np.dot(y*w,np.maximum(m-c,0)),
                   candidate_accepted_failures_hidden_mismatch=np.dot(accepted_f,mismatch),
                   candidate_accepted_hidden_mismatch_fraction=np.dot(w*m,mismatch)/sum(w*m),
                   candidate_accepted_failure_hidden_mismatch_fraction=np.dot(accepted_f,mismatch)/sum(accepted_f)
                       if sum(accepted_f)>0 else "")
    write_csv(dest/"diagnosis.csv",[diagnosis])
    np.savez_compressed(dest/"bootstrap.npz",**boot)
    return curves,frozen,stats,boot,calibration


def historic():
    rows=[]
    paired=[]
    for L in (4,6,11):
        with np.load(point_dir(11,L)/"archive_caliper.npz") as f:
            w,y=f["weight"],f["y"]
            s={k:f[k] for k in ("closed","caliper","virtual")}
            shots=int(f["shots"])
        with np.load(ARCHIVE/"d11_final"/f"test_predictions_L{L:02}.npz") as f:
            for k in ("d11_joint32","d11_hybrid32","d11_tc32","d11_tc16"):
                s[k]=logit(f[k])
        candidate=point_dir(11,L)/"archive_candidate.npz"
        if candidate.exists():
            with np.load(candidate) as f:
                s["frozen_candidate"]=f["z"]
        for k,z in s.items():
            r,counts,*_=Policy(z).ranked(w,w*y)
            for j,a in enumerate(GRID):
                rows.append(dict(d=11,L=L,method=k,shots=shots,failures=int(y.sum()),coverage=a,
                                 accepted_failures=counts[j],risk=r[j],nAURC=area(r,y.sum()/shots)))
        if "frozen_candidate" in s:
            methods=("frozen_candidate","closed","caliper","d11_joint32","virtual")
            policies={k:Policy(s[k]) for k in methods}
            yy=y.astype(bool)
            strata=[(np.flatnonzero(yy),np.flatnonzero(~yy),shots)]
            rng=np.random.default_rng([1205688,L])
            boot=np.empty((2000,len(methods)))
            bw=np.empty_like(w,float)
            for rep in range(len(boot)):
                resample(strata,rng,bw)
                for j,k in enumerate(methods):
                    boot[rep,j]=policies[k].ranked(bw,bw*y)[0][3]
            risks=[policies[k].ranked(w,w*y)[0][3] for k in methods]
            for j,k in enumerate(methods[1:],start=1):
                diff=boot[:,0]-boot[:,j]
                ranks=ratio(boot[:,0],boot[:,j])
                paired.append(dict(d=11,L=L,reference=k,candidate_risk=risks[0],reference_risk=risks[j],
                                   delta=risks[0]-risks[j],delta_low95=ci(diff,.025),delta_high95=ci(diff,.975),
                                   ratio=ratio(risks[0],risks[j]),ratio_upper_one_sided95=ci(ranks,.95)))
    write_csv(OUT/"archived_paired.csv",rows)
    if paired:
        write_csv(OUT/"archive_comparisons.csv",paired)


def finalize(B):
    freeze=json.loads((OUT/"freeze.json").read_text())
    winner,tag=freeze["winner"],freeze["tag"]
    tot_curves,tot_frozen,cal=[],[],[]
    points={}
    for d,L in POINTS:
        curves,frozen,stats,boot,calibration=point(d,L,tag,winner,B)
        tot_curves.extend(curves)
        tot_frozen.extend(frozen)
        cal.extend(calibration)
        points[d,L]=stats,boot
        print(d,L,"evaluated",flush=True)
    write_csv(OUT/"risk_coverage.csv",tot_curves)
    write_csv(OUT/"frozen_policy.csv",tot_frozen)
    write_csv(OUT/"calibration.csv",cal)
    comparisons=[]
    gains=[]
    for d,L in POINTS:
        stats,boot=points[d,L]
        ls,lb=points[d,d]
        for reference in ("virtual","frozen" if d==11 else "joint","closed"):
            a=stats[winner]["risk"]
            b=stats[reference]["risk"]
            delta=boot[winner][:,0]-boot[reference][:,0]
            rat=ratio(boot[winner][:,0],boot[reference][:,0])
            gains.append(dict(d=d,L=L,winner=winner,reference=reference,candidate=a,baseline=b,
                         delta=a-b,delta_low95=ci(delta,.025),delta_high95=ci(delta,.975),
                         risk_ratio=ratio(a,b),ratio_low95=ci(rat,.025),ratio_high95=ci(rat,.975)))
        for m,b in boot.items():
            a=stats[m]
            ref=stats["closed"]
            vc=ratio(b[:,0],boot["closed"][:,0])
            ac=ratio(b[:,1],boot["closed"][:,1])
            vl=ratio(b[:,0],lb["virtual"][:,0])
            diff=b[:,0]-boot["closed"][:,0]
            u95=ci(vc,.95)
            au=ci(ac,.95)
            enough=min(a["accepted_errors"],ref["accepted_errors"])>=20
            comparisons.append(dict(d=d,L=L,method=m,risk80=a["risk"],accepted_failures=a["accepted_errors"],
                risk80_low95=ci(b[:,0],.025),risk80_high95=ci(b[:,0],.975) if a["accepted_errors"]>0 else "",nAURC=a["area"],
                closed_risk=ref["risk"],closed_failures=ref["accepted_errors"],delta=a["risk"]-ref["risk"],
                delta_low95=ci(diff,.025),delta_high95=ci(diff,.975),ratio=ratio(a["risk"],ref["risk"]),
                ratio_low95=ci(vc,.025),ratio_upper_one_sided95=u95,area_ratio=ratio(a["area"],ref["area"]),
                area_ratio_upper_one_sided95=au,virtual_long_risk=ls["virtual"]["risk"],
                long_ratio=ratio(a["risk"],ls["virtual"]["risk"]),long_ratio_low95=ci(vl,.025),
                long_ratio_high95=ci(vl,.975),risk_over_prior=a["normalized_risk"],
                virtual_long_over_prior=ls["virtual"]["normalized_risk"],events_sufficient=enough,
                passes_both=bool(enough and u95<=1.10 and au<=1.10)))
    write_csv(OUT/"comparisons.csv",comparisons)
    write_csv(OUT/"improvements.csv",gains)
    diagnosis=[]
    for d,L in POINTS:
        with (point_dir(d,L)/"diagnosis.csv").open() as file:
            import csv
            diagnosis.extend(csv.DictReader(file))
    write_csv(OUT/"diagnosis.csv",diagnosis)
    historic()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive-only",action="store_true")
    a=p.parse_args()
    historic() if a.archive_only else finalize(2000)
