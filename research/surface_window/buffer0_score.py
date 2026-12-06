"""Risk scores on the exact same retained shots. Only the oracle sees the readout."""
import argparse
import json
import resource
import time
import numpy as np
from buffer0_data import DEST
from data import POINTS,load_prepared,point_dir,save
from features import weights
from predict_visible import Estimator
from cascade_postselection.window_endpoint import zero_buffer


def score(d,L,registered_z=False):
    root = DEST/'registered_z' if registered_z else DEST
    dest = root/f"d{d}_L{L}"
    with np.load(dest/"shots.npz") as f:
        bits = f['packed']
        open_pred,closed_pred = f['visible_prediction'],f['closed_prediction']
    point = zero_buffer(load_prepared(point_dir(d,L)/"point"),require_registered_z=registered_z)
    candidate = Estimator(d,L,point=point)
    open_classes = type(candidate.match.original)()
    for i,j,e in candidate.match.original.edges():
        if j is None:
            open_classes.add_boundary_edge(i,weight=e["weight"])
        else:
            open_classes.add_edge(i,j,weight=e["weight"])
    open_classes.set_boundary_nodes(set(point.hidden))
    t = time.monotonic()
    scores = []
    for off in range(0,len(bits),32):
        b = slice(off,off+32)
        det = np.unpackbits(bits[b],axis=1,count=point.circuit.num_detectors,bitorder="little")
        vis = det[:,point.visible]
        model,gap = candidate.batch(vis,return_gap=True)
        visible_full = np.zeros_like(det)
        visible_full[:,point.visible] = vis
        open_cost = weights(open_classes,visible_full)
        open_signed = (open_cost[:,1]-open_cost[:,0])*(1.-2.*open_pred[b])
        # The open root minimizes cost over both hidden syndrome and logical class.
        if np.min(open_signed) < -2e-4:
            raise ValueError("free-sector minimum does not match open decoder")
        closed_cost,closed_for_open = candidate.match.offline(det,open_pred[b])
        closed_for_closed = (closed_cost[:,1]-closed_cost[:,0])*(1.-2.*closed_pred[b])
        if registered_z:
            assert not det[:,point.hidden].any()
            np.testing.assert_allclose(gap,np.abs(closed_cost[:,1]-closed_cost[:,0]),atol=2e-5)
        if off == 0:
            np.testing.assert_allclose(gap[:4],candidate.match.ref.virtual(vis[:4]).gap,atol=2e-5)
        scores.append(np.column_stack([model,-gap,-open_signed,-closed_for_open,-closed_for_closed,
                                      -np.abs(closed_cost[:,1]-closed_cost[:,0])]))
    values = np.concatenate(scores)
    keys = ('wall_multi','virtual','open_class_gap','closed_for_open','closed_for_closed','closed_abs')
    save(dest/'scores.npz',**dict(zip(keys,values.T)))
    stats = dict(seconds=time.monotonic()-t,rows=len(bits),maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (dest/'score_stats.json').write_text(json.dumps(stats,indent=2))
    print(d,L,stats,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('index',type=int)
    parser.add_argument('--registered-z',action='store_true')
    args = parser.parse_args()
    score(*POINTS[args.index],args.registered_z)
