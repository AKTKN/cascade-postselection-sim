"""Recover closed gaps on the exact archived Caliper population without rerunning Caliper."""
import json
from pathlib import Path
import numpy as np
import pymatching
from data import ARCHIVE, point_dir, save, load_prepared
from features import Margins, weights


def recover(L):
    dest=point_dir(11,L)
    original=ARCHIVE/"d11_casecontrol_test_final"/f"L{L:02}"
    meta=json.loads((original/"selection_metadata.json").read_text())
    mfile=ARCHIVE.parent/"provenance/physical_dataset_manifests.json"
    manifests={r["path"]:r["contents"] for r in json.loads(mfile.read_text())}
    p=load_prepared(dest/"point")
    assert meta["circuit_sha256"]==p.receipt["circuit_sha256"]
    match=pymatching.Matching.from_detector_error_model(p.circuit.detector_error_model(decompose_errors=True))
    gap=Margins(p,11,L).original
    with np.load(original/"selection.npz") as f:
        sel=dict(f)
    n=len(sel["failure"])
    pred=np.empty(n,np.uint8)
    signed=np.full(n,np.nan)
    for shard in meta["source_shards"]:
        relative=Path(shard["file"])
        path=(Path(str(relative).split("/open_window_learning/",1)[1]) if relative.is_absolute() else
              Path(meta["source_dataset"].split("/open_window_learning/",1)[1])/relative)
        manifest=manifests[(path.parent.parent/"metadata.json").as_posix()]
        assert manifest["circuit_sha256"]==meta["circuit_sha256"]
        rec=next(a for a in manifest["shards"] if Path(a["file"]).name==path.name)
        bits,obs=p.circuit.compile_detector_sampler(seed=rec["seed"]).sample(rec["shots"],separate_observables=True,bit_packed=True)
        mask=np.flatnonzero(sel["source_shard_id"]==shard["task_id"])
        rows=sel["source_shard_row_id"][mask]
        assert np.array_equal(rows+shard["global_row_offset"],sel["source_global_row_id"][mask])
        full=np.unpackbits(bits[rows],axis=1,bitorder="little",count=p.circuit.num_detectors)
        assert np.array_equal(np.packbits(full[:,p.visible],axis=1,bitorder="little"),sel["visible_packed"][mask])
        pred[mask]=match.decode_batch(full).ravel()
        assert np.array_equal(sel["failure"][mask],pred[mask]^obs[rows,0])
        c=weights(gap,full)
        signed[mask]=(c[:,1]-c[:,0])*(1.-2.*pred[mask])
    assert np.isfinite(signed).all()
    with np.load(original/"scores.npz") as sc:
        save(dest/"archive_caliper.npz",ids=sel["source_global_row_id"],y=sel["failure"],weight=sel["weight"],
             virtual=-sc["virtual_gap"],caliper=-sc["caliper_score"],closed=-signed,shots=meta["physical_shots"])
    print(L,meta["physical_shots"],n,int(np.sum(sel["failure"])),flush=True)


if __name__=="__main__":
    for L in (4,6,11):
        recover(L)
