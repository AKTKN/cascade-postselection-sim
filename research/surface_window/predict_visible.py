"""Score packed, little-endian visible checks in the prepared fingerprinted detector order."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from data import ARCHIVE,OUT,POINTS,point_dir,load_prepared,save
from features import Margins
from alternatives import Alternatives
from wall import Wall
from boost import METHODS,CatBoostClassifier,inputs
from select_model import BLENDS


class Estimator:
    def __init__(self,d,L,method=None,point=None):
        freeze=json.loads((OUT/"freeze.json").read_text())
        self.method=method or freeze["winner"]
        self.tag=freeze["tag"]
        self.d,self.L=d,L
        self.p=p=point or load_prepared(point_dir(d,L)/"point")
        parts=BLENDS.get(self.method,{self.method:1.})
        self.parts={("frozen" if d==11 else "transfer") if k=="cnn" else k:v for k,v in parts.items()}
        self.match=Margins(p,d,L)
        self.alt=(Alternatives(self.match) if self.parts.keys()&{"multi","student","wall","wall_student","correlated","physics_mix","bagged"} else None)
        self.wall=Wall(p,d,L) if self.parts.keys()&{"wall","wall_student","bagged"} else None
        if "bagged" in self.parts:
            from bag import load
            self.bag=load()
        self.boost={}
        self.neural={}
        for k in self.parts:
            if k in METHODS:
                m=CatBoostClassifier()
                m.load_model(str(OUT/f"{self.tag}_{k}.cbm"))
                self.boost[k]=m
            elif k in ("joint","joint_initial","frozen","transfer"):
                import torch
                from cascade_decoder.open_window import load_checkpoint
                from cascade_decoder.open_window.inputs import SurfaceWindow
                torch.set_num_threads(2)
                self.window=SurfaceWindow(p.circuit.get_detector_coordinates(),p.visible,p.hidden,
                                          distance=d,rounds=L,p=.005)
                path=(ARCHIVE/"d11_joint32/model.pt" if k=="frozen" else
                      OUT/f"{ {'joint':'updated','joint_initial':'joint'}.get(k,k)}_d{d}.pt")
                self.neural[k]=load_checkpoint(path)[0]

    def batch(self,vis,return_gap=False,return_wall_features=False):
        x,h=self.match.online(vis)
        alt=self.alt.online(vis,h) if self.alt else None
        wall=self.wall.online(vis,h) if self.wall else None
        out={"virtual":-x[:,0]}
        if alt is not None:
            out.update(correlated=-alt[:,0],physics_mix=-(.5*x[:,0]+.6*alt[:,0]+.3*x[:,7]))
        for k,model in self.boost.items():
            feats=inputs(self.d,self.L,x,alt,k)
            if k.startswith("wall"):
                feats=np.column_stack([feats,wall])
            out[k]=model.predict(feats,prediction_type="RawFormulaVal",thread_count=2)-np.log(200.)
        if "bagged" in self.parts:
            from bag import score
            fs=inputs(self.d,self.L,x,alt,"multi")
            out["bagged"]=score(self.bag,{"multi":fs,"wall":np.column_stack([fs,wall])})
        if self.neural:
            import torch
            ctx=self.window.context(len(vis),virtual_gap=x[:,0],root_weight=x[:,1],virtual_hidden=h)
            with torch.inference_mode():
                tok=torch.from_numpy(self.window.tokens(vis))
                for k,model in self.neural.items():
                    out[k]=model(tok,torch.from_numpy(ctx))["risk_logit"].numpy()
        score = sum(self.parts[k]*out[k] for k in self.parts)
        if return_wall_features:
            if wall is None:
                raise ValueError("wall features require a wall model")
            return score,np.column_stack([inputs(self.d,self.L,x,alt,"wall"),wall])
        return (score,x[:,0]) if return_gap else score

    def __call__(self,packed):
        n=len(self.p.visible)
        if packed.dtype!=np.uint8 or packed.ndim!=2 or packed.shape[1]!=(n+7)//8:
            raise ValueError(f"expected packed uint8 rows with {(n+7)//8} columns")
        if n%8 and np.any(packed[:,-1]>>(n%8)):
            raise ValueError("nonzero padding in packed visible rows")
        return np.concatenate([self.batch(np.unpackbits(b,axis=1,count=n,bitorder="little"))
                               for b in (packed[i:i+32] for i in range(0,len(packed),32))]) if len(packed) else np.empty(0)


def verify():
    from select_model import scores,write_csv
    freeze=json.loads((OUT/"freeze.json").read_text())
    timings=[]
    for d,L in POINTS:
        start=time.monotonic()
        estimator=Estimator(d,L)
        dest=point_dir(d,L)
        with np.load(dest/"select.npz") as f:
            det=f["packed"][:128]
        vis=np.unpackbits(det,axis=1,bitorder="little")[:,estimator.p.visible]
        ready=time.monotonic()
        pred=estimator(np.packbits(vis,axis=1,bitorder="little"))
        end=time.monotonic()
        orig=scores(d,L,"select",freeze["tag"])[freeze["winner"]][:len(pred)]
        np.testing.assert_allclose(orig,pred,rtol=2e-6,atol=4e-6)
        timings.append(dict(d=d,L=L,rows=len(pred),init_s=ready-start,ms_per_shot=1000*(end-ready)/len(pred),
                            max_abs_error=np.max(abs(pred-orig))))
        if d==11:
            with np.load(ARCHIVE/"d11_casecontrol_test_final"/f"L{L:02}"/"selection.npz") as f:
                packed=f["visible_packed"]
            save(dest/"archive_candidate.npz",z=estimator(packed))
    write_csv(OUT/"visible_inference_check.csv",timings)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    p.add_argument("--distance",type=int)
    p.add_argument("--rounds",type=int)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.verify:
        verify()
    else:
        if (a.distance,a.rounds) not in POINTS or a.input is None or a.output is None:
            p.error("supply a supported distance, rounds, input .npy and output .npy")
        np.save(a.output,Estimator(a.distance,a.rounds)(np.load(a.input,mmap_mode="r")))
