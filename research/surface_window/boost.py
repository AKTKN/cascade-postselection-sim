"""Rank visible syndromes with gradient boosting and a training-only closed-risk teacher."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from data import OUT, POINTS, point_dir, save

if os.environ.get("CATBOOST_SITE"):
    sys.path.append(os.environ["CATBOOST_SITE"])
from catboost import CatBoostClassifier

METHODS=("aggregates","boundary","multi","student","wall","wall_student")


def inputs(d,L,x,alt,kind):
    # Direction and scale are shared across geometries. Include the raw features too.
    columns=[np.tile([d,L,L/d],(len(x),1)),x[:,:3],x[:,9:]]
    if kind!="aggregates":
        columns += [x[:,3:9]]
    if kind in ("multi","student","wall","wall_student"):
        gaps=alt[:,[1,3,5]]
        columns += [alt[:,:7],alt[:,7:]-x[:,1:2],np.min(gaps,axis=1)[:,None],gaps.mean(1)[:,None]]
    return np.column_stack(columns)


def teacher(closed,y,w):
    def objective(t):
        z=t[0]-t[1]*closed
        weighted=w/w.sum()
        err=weighted*(expit(z)-y)
        return np.dot(weighted,np.logaddexp(0,z)-y*z),np.array([sum(err),-err@closed])
    fit=minimize(objective,[-1,.4],jac=True,method="L-BFGS-B",bounds=[(-12,4),(.01,4)],tol=1e-12)
    return expit(fit.x[0]-fit.x[1]*closed),fit.x.tolist()


def read(d,L,split,kind,training):
    dest=point_dir(d,L)
    with np.load(dest/f"{split}_features.npz") as f:
        x=f["X"]
        closed=f["closed"] if training else None
    alt=None
    if kind in ("multi","student","wall","wall_student"):
        with np.load(dest/f"{split}_alt.npz") as f:
            alt=f["alt"]
    X=inputs(d,L,x,alt,kind)
    if kind.startswith("wall"):
        with np.load(dest/f"{split}_wall.npz") as f:
            X=np.column_stack([X,f["wall"]])
    if not training:
        return X
    with np.load(dest/f"{split}.npz") as raw:
        return X,closed,raw["y"],raw["weight"]


def fit(kind,splits,tag):
    Xs,ts,ws=[],[],[]
    fits={}
    for d,L in POINTS:
        chunks=[read(d,L,s,kind,True) for s in splits]
        x,c,y,w=[np.concatenate(a) for a in zip(*chunks)]
        t=y.astype(float)
        if kind in ("student","wall_student"):
            soft,fits[f"{d}_{L}"]=teacher(c,y,w)
            t=.75*soft+.25*t
        Xs.append(x)
        ts.append(t)
        ws.append(w/w.sum())
    # Exact importance change for class-tilted fractional cross entropy.
    X,t,w=map(np.concatenate,(Xs,ts,ws))
    tilt=200.
    adjust=1+(tilt-1)*t
    target=tilt*t/adjust
    weight=w*adjust
    model=CatBoostClassifier(iterations=550,depth=5,learning_rate=.055,l2_leaf_reg=8,
                             loss_function="CrossEntropy",thread_count=2,random_seed=1205481,
                             allow_writing_files=False,verbose=False)
    model.fit(X,target,sample_weight=weight/weight.mean())
    model.save_model(str(OUT/f"{tag}_{kind}.cbm"))
    (OUT/f"{tag}_{kind}.json").write_text(json.dumps(dict(splits=splits,teacher=fits,
        columns=X.shape[1],rows=len(X),class_tilt=tilt,params=model.get_params()),indent=2))


def predict(kind,splits,tag,points=POINTS):
    model=CatBoostClassifier()
    model.load_model(str(OUT/f"{tag}_{kind}.cbm"))
    for d,L in points:
        for s in splits:
            X=read(d,L,s,kind,False)
            z=model.predict(X,prediction_type="RawFormulaVal",thread_count=2)-np.log(200.)
            save(point_dir(d,L)/f"{s}_{tag}_{kind}.npz",z=z)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","predict"))
    p.add_argument("kind",choices=METHODS)
    p.add_argument("tag")
    p.add_argument("splits",nargs="+")
    a=p.parse_args()
    (fit if a.action=="fit" else predict)(a.kind,a.splits,a.tag)
