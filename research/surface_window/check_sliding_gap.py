"""Small paired control of Appendix C Fig. 24 using explicit native graph cuts."""
import argparse
import json

import numpy as np
import pymatching
import stim

from cascade_postselection.catalog_source import terminal_z
from check_virtual_gap import TMP,disagree
from metrics import Policy
from window_cut import Cut,NativeGraph,incidence


def schedule(g,t,d,buffer,T):
    available = np.ones(len(g.left),bool)
    result = []
    start = 0
    while start < T:
        stop = start+d+buffer
        final = stop>=T
        core = (t>=start)&((t<start+d) | final)
        nodes = np.flatnonzero((t>=start)&((t<stop)|final))
        win = Cut(g,nodes,core,available)
        result.append(win)
        available[win.ends] = False
        if final:
            break
        start += d
    if available.any():
        raise AssertionError("uncommitted physical edges")
    return result


def main(p,n):
    d = 7
    T = 10*d
    gen = stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=T,
        after_clifford_depolarization=p,before_round_data_depolarization=p,
        after_reset_flip_probability=p,before_measure_flip_probability=p)
    c = terminal_z(gen,p)[0]
    dem = c.detector_error_model(decompose_errors=True)
    native = pymatching.Matching.from_detector_error_model(dem)
    g = NativeGraph(dem)
    t = np.array([v[2] for v in c.get_detector_coordinates().values()])
    assert t.max()==T
    all_nodes = np.arange(g.n)
    glob = Cut(g,all_nodes,np.ones(g.n,bool),np.ones(len(g.left),bool))
    schedules = {b:schedule(g,t,d,b,T) for b in (0,d)}
    seed = 207000+round(p*1e6)
    sample = c.compile_detector_sampler(seed=seed)
    stats = {b:[] for b in schedules}
    idx=np.arange(len(g.left))
    two=g.right>=0
    parity=incidence(np.r_[g.left,g.right[two]],np.r_[idx,idx[two]],g.n,len(idx))
    for off in range(0,n,64):
        det,obs = sample.sample(min(64,n-off),separate_observables=True)
        det = det.astype(np.uint8)
        cg = glob.class_costs(det)
        global_gap = abs(cg[:,0]-cg[:,1])
        gp = native.decode_batch(det).ravel()
        expected = cg[np.arange(len(det)),gp]
        np.testing.assert_allclose(expected,cg.min(axis=1),atol=7e-5)
        for b,wins in schedules.items():
            work = det.copy()
            committed = np.zeros((len(det),len(g.left)),np.uint8)
            gaps = []
            for win in wins:
                gap,e,_ = win.solve(work[:,win.nodes])
                work ^= (win.carry @ e.T).T & 1
                mask = np.isin(win.ids,win.ends)
                committed[:,win.ids[mask]] = e[:,mask]
                gaps.append(gap)
            assert np.array_equal((parity @ committed.T).T & 1,det)
            pred = committed[:,g.logical].sum(axis=1).astype(np.uint8)&1
            min_gap = np.min(gaps,axis=0)
            stats[b].append(np.column_stack([global_gap,min_gap,gp^obs[:,0],pred^obs[:,0]]))
    results = []
    for b,parts in stats.items():
        gc,gw,fc,fw=np.concatenate(parts).T
        diff=disagree(gw,gc)
        post = {}
        for name,gap,failure in [('global',gc,fc),('sliding',gw,fw),('sliding_on_global_label',gw,fc)]:
            r,k,*_ = Policy(-gap).ranked(np.ones_like(gap),failure)
            post[name]=dict(ler20=float(r[3]),accepted_failures20=float(k[3]))
        results.append(dict(d=d,p=p,total_rounds=T,commit=d,buffer=b,shots=n,seed=seed,
                different_at_1pct=int(diff.sum()),fraction_diff=float(diff.mean()),
                underestimated=int(np.sum(diff & (gw<gc))),overestimated=int(np.sum(diff & (gw>gc))),
                median_global=float(np.median(gc)),median_sliding=float(np.median(gw)),
                at_20pct_abort=post,global_failures=int(fc.sum()),sliding_failures=int(fw.sum()),windows=len(schedules[b])))
    TMP.mkdir(parents=True,exist_ok=True)
    (TMP/f'sliding_{p}.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=float)
    ap.add_argument('--shots',type=int,default=16384)
    args=ap.parse_args()
    main(args.p,args.shots)
