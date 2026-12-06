"""Average decorrelated shallow boosters, with training-only soft targets in two members."""
import argparse
import json
import numpy as np
from data import OUT,POINTS,point_dir,save
from boost import CatBoostClassifier,read,teacher,inputs
# feature family, depth, teacher mixing, seed
MEMBERS=[("multi",4,0.,137),("multi",6,.25,293),("wall",4,.45,431),("wall",6,0.,557)]


def fit():
    for j,(kind,depth,mix,seed) in enumerate(MEMBERS):
        rng=np.random.default_rng(seed)
        Xs,ts,ws=[],[],[]
        for d,L in POINTS:
            chunks=[read(d,L,s,kind,True) for s in ("train","augment")]
            x,c,y,w=[np.concatenate(t) for t in zip(*chunks)]
            mask=rng.random(len(y))<.85
            x,c,y,w=x[mask],c[mask],y[mask],w[mask]
            t=y.astype(float)
            if mix:
                t=(1-mix)*t+mix*teacher(c,y,w)[0]
            Xs.append(x)
            ts.append(t)
            ws.append(w/w.sum())
        X,t,w=map(np.concatenate,(Xs,ts,ws))
        adjust=1+199*t
        w=w*adjust
        model=CatBoostClassifier(iterations=680,depth=depth,learning_rate=.042,l2_leaf_reg=8,
                                 loss_function="CrossEntropy",thread_count=2,random_seed=seed,
                                 allow_writing_files=False,verbose=False)
        model.fit(X,200*t/adjust,sample_weight=w/w.mean())
        model.save_model(str(OUT/f"expanded_bag{j}.cbm"))
        print(j,len(t),flush=True)


def load():
    models=[]
    for j,_ in enumerate(MEMBERS):
        model=CatBoostClassifier()
        model.load_model(str(OUT/f"expanded_bag{j}.cbm"))
        models.append(model)
    return models


def score(models,feats):
    z=[m.predict(feats[kind],prediction_type="RawFormulaVal",thread_count=2)
       for m,(kind,*_) in zip(models,MEMBERS)]
    return np.mean(z,axis=0)-np.log(200.)


def predict(splits,points=POINTS):
    models=load()
    for d,L in points:
        for split in splits:
            feat={k:read(d,L,split,k,False) for k in ("multi","wall")}
            save(point_dir(d,L)/f"{split}_expanded_bagged.npz",z=score(models,feat))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","predict"))
    p.add_argument("splits",nargs="*")
    a=p.parse_args()
    fit() if a.action=="fit" else predict(a.splits)
