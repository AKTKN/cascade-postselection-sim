"""Compute deployable features solely from visible bits. Closed scores stay separate."""
import argparse
import resource
import time
import numpy as np
from cascade_postselection.window_endpoint import matching_dem
import pymatching
from data import POINTS, SPLITS, point_dir, save, load_prepared
from cascade_postselection.surface_gap import SurfaceGap


def weights(graph, syndrome):
    inputs = np.repeat(np.column_stack([syndrome, np.zeros(len(syndrome), np.uint8)]), 2, axis=0)
    inputs[1::2, -1] = 1
    return graph.decode_batch(inputs, return_weights=True)[1].reshape(-1, 2)


class Margins:
    def __init__(self, point, d, L):
        self.point = point
        dem = matching_dem(point)
        self.ref = SurfaceGap(dem, point.visible, point.hidden)
        self.original = pymatching.Matching()
        self.discount = pymatching.Matching()
        self.soft = pymatching.Matching()
        self.soft3 = pymatching.Matching()
        self.root = pymatching.Matching()
        n = dem.num_detectors
        coords = point.circuit.get_detector_coordinates()
        self.coords = np.array([coords[i] for i in point.visible])[:, :3]
        self.d, self.L = d, L
        labels = {h: j+1 for j, h in enumerate(point.hidden)}
        labels[n] = 0
        self.root.ensure_num_fault_ids(len(labels))
        for i, j, edge in self.ref.full.edges():
            w = edge["weight"]
            time_indices = [coords[v][2] for v in (i, j) if v is not None and v < n]
            near = max(time_indices, default=0) >= L-1
            ids = {labels[v] for v in (i, j) if v in labels}
            for graph, cost, faults in ((self.original, w, set()), (self.discount, w*(.55 if near else 1.), set()),
                                         (self.soft, w, set()), (self.soft3, w, set()), (self.root, w, ids)):
                if j is None:
                    graph.add_boundary_edge(i, weight=cost, fault_ids=faults)
                else:
                    graph.add_edge(i, j, weight=cost, fault_ids=faults)
        self.root.set_boundary_nodes(set(self.ref.open.boundary))
        for h in point.hidden:
            self.soft.add_boundary_edge(h, weight=1.5, merge_strategy="smallest-weight")
            self.soft3.add_boundary_edge(h, weight=3.5, merge_strategy="smallest-weight")

    def online(self, vis):
        p = self.point
        n = p.circuit.num_detectors
        inputs = np.zeros((len(vis), n+1), np.uint8)
        inputs[:, p.visible] = vis
        parities, root_weight = self.root.decode_batch(inputs, return_weights=True)
        root_h = parities[:, 1:]
        full = inputs[:, :-1].copy()
        full[:, p.hidden] = root_h
        costs = weights(self.original, full)
        root_class = parities[:, 0]
        assert np.allclose(costs[np.arange(len(full)), root_class], root_weight, atol=2e-5)
        gap = abs(costs[:, 0]-costs[:, 1])
        features = [gap, root_weight, root_h.sum(1)]
        for graph in (self.soft, self.soft3, self.discount):
            alt = weights(graph, full)
            features.extend([(alt[:, 1]-alt[:, 0])*(1.-2.*root_class), np.min(alt, axis=1)-root_weight])
        x, y, t = self.coords.T
        for period in (t==self.L-1, t>=self.L-2, t<self.L-2):
            for mask in (period, period & (y<=4), period & (y>=2*self.d-4),
                         period & (x<=4), period & (x>=2*self.d-4)):
                features.append(vis[:, mask].sum(1))
        return np.column_stack(features).astype(np.float32), root_h

    def offline(self, full, pred):
        c = weights(self.original, full)
        signed = (c[:, 1]-c[:, 0])*(1.-2.*pred)
        return c, signed


def process(d,L,splits=SPLITS):
    dest = point_dir(d,L)
    point = load_prepared(dest/"point")
    m = Margins(point,d,L)
    for split in splits:
        inp, out = dest / (split+".npz"), dest / (split+"_features.npz")
        if out.exists():
            continue
        with np.load(inp) as raw:
            packed, pred = raw["packed"], raw["pred"]
        start = time.monotonic()
        chunks = []
        for i in range(0,len(packed),64):
            full = np.unpackbits(packed[i:i+64], axis=1, count=point.circuit.num_detectors, bitorder="little")
            vis = full[:,point.visible]
            a,h = m.online(vis)
            c,s = m.offline(full,pred[i:i+64])
            if i == 0:
                ref = m.ref.virtual(vis[:8])
                assert np.array_equal(ref.hidden,h[:8]) and np.allclose(ref.gap,a[:8,0],atol=2e-5)
                assert np.allclose(c[:8],m.ref.class_weights(full[:8]),atol=2e-5)
            mismatch = np.any(h!=full[:,point.hidden],axis=1)
            chunks.append((a,np.packbits(h, axis=1, bitorder="little"),c,s,mismatch))
        X,root,c,s,mismatch = [np.concatenate(ch) for ch in zip(*chunks)]
        save(out, X=X, root=root, costs=c, closed=s, mismatch=mismatch)
        print(d,L,split,len(X),round(time.monotonic()-start,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int)
    parser.add_argument("splits",nargs="*")
    args=parser.parse_args()
    process(*POINTS[args.index], splits=args.splits or SPLITS)
