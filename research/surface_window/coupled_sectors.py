"""Two physical correction chains, same unobserved terminal syndrome, opposite logical parity."""

import argparse
import time
import numpy as np
import pymatching
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from data import POINTS, point_dir, load_prepared, save
from hidden_mixture import WORK
from window_cut import NativeGraph


class CoupledSectors:
    def __init__(self, p, d, L):
        g = NativeGraph(p.circuit.detector_error_model(decompose_errors=True))
        both = g.right >= 0
        adj = coo_matrix(
            (np.ones(both.sum()), (g.left[both], g.right[both])), shape=(g.n, g.n)
        )
        _, cc = connected_components(adj, directed=False)
        z = set(np.flatnonzero(cc == cc[g.left[g.logical][0]]))
        v = [n for n in p.visible if n in z]
        h = list(p.hidden)
        self.vcols = [j for j, n in enumerate(p.visible) if n in z]
        self.v = len(v)
        self.h = len(h)
        loc = {n: i for i, n in enumerate(v + h)}
        et = [
            (loc[a], -1 if b < 0 else loc[b], w, o)
            for a, b, w, o in zip(g.left, g.right, g.weight, g.logical)
            if a in z
        ]
        self.base = pymatching.Matching()
        self.open = pymatching.Matching()
        self.logical = len(v) + len(h)
        for a, b, w, o in et:
            for graph in (self.base, self.open):
                if b >= 0:
                    graph.add_edge(a, b, weight=w)
                elif o:
                    graph.add_edge(a, self.logical, weight=w)
                else:
                    graph.add_boundary_edge(a, weight=w)
        self.open.set_boundary_nodes(set(range(self.v, self.logical + 1)))
        self.dual = []
        self.shared = 2 * self.v
        s0 = self.shared + self.h
        self.s0 = s0
        rng = np.random.default_rng(5971 + d * 13 + L)
        for lam, perturb in (
            (0.5, 0),
            (0.61, 0),
            (0.78, 0),
            (0.50, 0.25),
            (0.50, 0.48),
        ):
            dual = pymatching.Matching()
            intermediate = s0 + 4
            for a, b, w, o in et:
                jitter = np.exp(perturb * rng.normal()) if max(a, b) >= self.v else 1.0
                for side in (0, 1):

                    def mapped(i):
                        return (
                            i + side * self.v
                            if i < self.v
                            else self.shared + i - self.v
                        )

                    aa = mapped(a)
                    bb = mapped(b) if b >= 0 else s0 + (0 if o else 2) + side
                    flags = set()
                    if side == 0:
                        flags = {i - self.v for i in (a, b) if i >= self.v}
                    cost = w * (lam if side == 0 else 1 - lam) * jitter
                    # Duplicate hidden-hidden edges on the two sheets must keep
                    # distinct identities. A degree-two subdivision preserves parity.
                    if min(a, b) >= self.v:
                        dual.add_edge(
                            aa, intermediate, weight=cost / 2, fault_ids=flags
                        )
                        dual.add_edge(intermediate, bb, weight=cost / 2)
                        intermediate += 1
                    else:
                        dual.add_edge(aa, bb, weight=cost, fault_ids=flags)
            dual.ensure_num_fault_ids(self.h)
            dual.set_boundary_nodes({s0 + 2, s0 + 3})
            self.dual.append((dual, lam, perturb))

    def batch(self, vis):
        z = vis[:, self.vcols].astype(np.uint8)
        n = len(z)
        complete = np.zeros((n, self.logical + 1), np.uint8)
        complete[:, : self.v] = z
        _, root = self.open.decode_batch(complete, return_weights=True)
        candidates = []
        out = []
        for dual, lam, perturb in self.dual:
            inp = np.zeros((n, dual.num_nodes), np.uint8)
            inp[:, : self.v] = z
            inp[:, self.v : self.shared] = z
            inp[:, self.s0 + 1] = 1
            h, obj = dual.decode_batch(inp, return_weights=True)
            complete[:, self.v : self.logical] = h
            inp = np.repeat(complete, 2, axis=0)
            inp[1::2, -1] = 1
            c = self.base.decode_batch(inp, return_weights=True)[1].reshape(-1, 2)
            if perturb == 0:
                np.testing.assert_allclose(
                    c[:, 0] * lam + c[:, 1] * (1 - lam), obj, atol=8e-5, rtol=2e-6
                )
            a = c.min(1) - root
            b = c.max(1) - root
            out.extend([a, b, b - a, h.sum(1)])
            candidates.append(b)
        b = np.column_stack(candidates)
        out.extend([b.min(1), b.mean(1), b.std(1)])
        return np.column_stack(out).astype(np.float32)


def run(i, splits):
    d, L = POINTS[i]
    src = point_dir(d, L)
    p = load_prepared(src / "point")
    m = CoupledSectors(p, d, L)
    for split in splits:
        dest = WORK / f"d{d}_L{L}_{split}_coupled.npz"
        if dest.exists():
            continue
        with np.load(src / f"{split}.npz") as f:
            packed = f["packed"]
        t = time.monotonic()
        out = []
        for j in range(0, len(packed), 48):
            vis = np.unpackbits(packed[j : j + 48], axis=1, bitorder="little")[
                :, p.visible
            ]
            out.append(m.batch(vis))
        save(dest, features=np.concatenate(out))
        print(i, split, len(packed), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("i", type=int)
    ap.add_argument("splits", nargs="+")
    a = ap.parse_args()
    run(a.i, a.splits)
