"""Select one visible-only rule across all nine geometries before unlocking audit metrics."""
import argparse
import csv
import hashlib
import json
import numpy as np
from data import OUT, POINTS, point_dir
from metrics import summaries


def write_csv(path,rows):
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


BLENDS={
    "blend":{"student":.65,"cnn":.35},
    "blend_physics":{"student":.50,"cnn":.30,"physics_mix":.07},
    "blend_multi":{"student":.45,"multi":.30,"cnn":.25},
    "blend_supervised":{"multi":.60,"cnn":.25,"student":.15},
    "bagged_cnn":{"bagged":.80,"cnn":.20},
    "wall_blend":{"wall":.50,"wall_student":.25,"cnn":.25},
    "wall_multi":{"wall":.45,"multi":.30,"cnn":.25},
}


def scores(d,L,split,tag,with_cnn=True,with_ref=True):
    dest=point_dir(d,L)
    with np.load(dest/f"{split}_features.npz") as f:
        X=f["X"]
        values={"virtual":-X[:,0]}
        if with_ref:
            values.update(closed=-f["closed"],closed_abs=-abs(f["closed"]))
    with np.load(dest/f"{split}_alt.npz") as f:
        alt=f["alt"]
    values.update(correlated=-alt[:,0],physics_mix=-(.5*X[:,0]+.6*alt[:,0]+.3*X[:,7]))
    for k in ("aggregates","boundary","multi","student","wall","wall_student","bagged"):
        path=dest/f"{split}_{tag}_{k}.npz"
        if path.exists():
            with np.load(path) as f:
                values[k]=f["z"]
    if with_cnn:
        with np.load(dest/f"{split}_cnn.npz") as f:
            values.update(dict(f))
        if tag=="expanded":
            with np.load(dest/f"{split}_updated.npz") as f:
                values["joint_initial"]=values["joint"]
                values["joint"]=f["z"]
        for name,components in BLENDS.items():
            keys={key:("frozen" if d==11 else "transfer") if key=="cnn" else key for key in components}
            if all(source in values for source in keys.values()):
                values[name]=sum(weight*values[keys[key]] for key,weight in components.items())
    return values


def select(tag,freeze,with_cnn=True):
    rows=[]
    for d,L in POINTS:
        s=scores(d,L,"select",tag,with_cnn=with_cnn)
        with np.load(point_dir(d,L)/"select.npz") as f:
            result=summaries(s,f["weight"],f["y"])
        rows.extend(dict(d=d,L=L,method=k,**v) for k,v in result.items())
    write_csv(OUT/f"validation_{tag}.csv",rows)
    eligible=[r["method"] for r in rows if r["d"]==15 and r["L"]==15 and r["method"] not in ("closed","closed_abs")]
    board=sorted([dict(method=k,mean_nAURC=float(np.mean([r["nAURC"] for r in rows if r["method"]==k])),
                       mean_risk80=float(np.mean([r["risk80"] for r in rows if r["method"]==k]))) for k in eligible],
                 key=lambda r:r["mean_nAURC"])
    write_csv(OUT/f"leaderboard_{tag}.csv",board)
    print(tag,board,flush=True)
    if freeze:
        assert with_cnn and {"student","blend","aggregates","multi","joint"}<=set(eligible)
        files=sorted(OUT.glob(tag+"_*.cbm"))+sorted(OUT.glob("*_d*.pt"))
        record=dict(winner=board[0]["method"],tag=tag,selection="mean point nAURC .70-.95; first minimum",
                    seeds="independent train / augment / select / cal / audit / confirm",
                    N_audit="380000 plus fixed point-specific confirm tranche",
                    alpha=.80,ratio_margin=1.10,one_sided=.95,replicates=2000,
                    min_events_for_comparative_claim=20,model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        path=OUT/"freeze.json"
        if path.exists():
            assert json.loads(path.read_text())==record
        else:
            path.write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--without-cnn",action="store_true")
    a=p.parse_args()
    if a.freeze:
        for d,L in POINTS:
            for name in ("select_updated.npz","select_expanded_bagged.npz"):
                dependency=point_dir(d,L)/name
                if not dependency.exists():
                    raise FileNotFoundError(dependency)
    select(a.tag,a.freeze,not a.without_cnn)
