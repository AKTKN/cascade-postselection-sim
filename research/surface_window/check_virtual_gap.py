"""Audit the archived benchmark on its original draws, including independent edge-pinned solves."""
import argparse
import json
from pathlib import Path

import numpy as np

from data import POINTS,load_prepared,point_dir
from metrics import Policy
from window_cut import Cut,NativeGraph

RESULT = Path('docs/research/virtual_gap_audit')
TMP = Path('runs/virtual-gap-audit')


def disagree(a,b):
    return abs(a-b) > np.maximum(3e-5, .01*abs(b)-1e-10)


def audit(d,L):
    dst = point_dir(d,L)
    p = load_prepared(dst/'point')
    g = NativeGraph(p.circuit.detector_error_model(decompose_errors=True))
    cut = Cut(g,p.visible,np.ones(g.n,bool),np.ones(len(g.left),bool))
    full = Cut(g,np.arange(g.n),np.ones(g.n,bool),np.ones(len(g.left),bool))
    parts = []
    max_legacy_h = max_closed = max_same = 0.
    for split in ('audit','confirm'):
        with np.load(dst/f'{split}.npz') as raw,np.load(dst/f'{split}_features.npz') as legacy:
            packed, y, w = raw['packed'],raw['y'],raw['weight']
            vg, cached_root, cached_costs, signed = legacy['X'][:,0],legacy['root'],legacy['costs'],legacy['closed']
        for j in range(0,len(y),48):
            idx = slice(j,j+48)
            bits = np.unpackbits(packed[idx],axis=1,count=g.n,bitorder='little')
            v = bits[:,p.visible]
            anchor,edges,_ = cut.solve(v)
            old_h = np.unpackbits(cached_root[idx],axis=1,count=len(p.hidden),bitorder='little')
            fresh_h = ((cut.outside @ edges.T).T & 1)[:,p.hidden]
            c = full.class_costs(bits)
            true_gap = abs(c[:,1]-c[:,0])
            same = np.all(bits[:,p.hidden]==old_h,axis=1)
            max_closed = max(max_closed,float(abs(c-cached_costs[idx]).max()))
            if same.any():
                max_same = max(max_same,float(abs(vg[idx][same]-true_gap[same]).max()))
            bits[:,p.hidden] = old_h
            vs = full.class_costs(bits)
            max_legacy_h = max(max_legacy_h,float(abs(abs(vs[:,1]-vs[:,0])-vg[idx]).max()))
            bits[:,p.hidden] = fresh_h
            fs = full.class_costs(bits)
            pin = abs(fs[:,1]-fs[:,0])
            if np.any(anchor+3e-5 < pin):
                raise AssertionError("pinning additional edges reduced the class gap")
            parts.append(np.column_stack([w[idx],y[idx],vg[idx],pin,anchor,true_gap,signed[idx],same,
                                          np.all(old_h==fresh_h,axis=1)]))
    w,y,vg,pin,anchor,closed,signed,same,same_root = np.concatenate(parts).T
    if max(max_legacy_h,max_closed,max_same)>3e-5:
        raise AssertionError("archived class costs failed native graph verification")
    def avg(x):
        return float(np.average(x,weights=w))
    scores = {}
    for k,values in [('archived_virtual',vg),('native_virtual',pin),('edge_pinned',anchor),
                     ('closed_absolute',closed),('archived_closed_signed',signed)]:
        risk,fail,th,tie = Policy(-values).ranked(w,w*y)
        scores[k]=dict(ler20=risk[3],accepted_failures20=fail[3],threshold20=-th[3],
                       fraction_diff_1pct_from_closed=avg(disagree(values,closed)))
    result = dict(d=d,L=L,N=round(w.sum()),n_kept=len(w),failures=int(y.sum()),
        same_hidden=avg(same),same_open_completion=avg(same_root),same_hidden_among_failures=float(same[y==1].mean()),
        fraction_different_1pct_edge_vs_parity=avg(disagree(anchor,pin)),
        max_abs_closed_cost_difference=max_closed,max_abs_virtual_gap_difference_given_cached_root=max_legacy_h,
        max_abs_gap_difference_when_hidden_agrees=max_same,methods=scores)
    TMP.mkdir(parents=True,exist_ok=True)
    (TMP/f'd{d}_L{L}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(d,L,scores,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('index',type=int)
    args=ap.parse_args()
    audit(*POINTS[args.index])
