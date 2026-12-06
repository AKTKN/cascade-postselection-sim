"""Native surface matching edges and the temporal cut in Mishima et al., Appendix C."""
import numpy as np
import pymatching
from scipy.sparse import csr_matrix


def incidence(rows, columns, n_rows, n_edges):
    return csr_matrix((np.ones(len(rows), np.uint8), (rows, columns)), shape=(n_rows, n_edges))


class NativeGraph:
    def __init__(self, dem):
        native = pymatching.Matching.from_detector_error_model(dem)
        self.n = dem.num_detectors
        edges = native.edges()
        if native.boundary or native.num_nodes != self.n or dem.num_observables != 1:
            raise ValueError("expected a single-observable graph with implicit spatial boundaries")
        if any(e['fault_ids'] and (e['fault_ids'] != {0} or j is not None) for i,j,e in edges):
            raise ValueError("the marked spatial boundary must consist of logical half-edges")
        self.left = np.array([i for i,j,e in edges])
        self.right = np.array([-1 if j is None else j for i,j,e in edges])
        self.weight = np.array([e['weight'] for i,j,e in edges])
        self.logical = np.array([bool(e['fault_ids']) for i,j,e in edges])


class Cut:
    """Only nodes in the current window and as-yet uncommitted incident edges enter its solve."""
    def __init__(self, g, nodes, committed, eligible):
        self.nodes = np.asarray(nodes)
        k = len(nodes)
        local = np.full(g.n+1,-1,int)
        local[self.nodes] = np.arange(k)
        a,b = local[g.left],local[g.right]
        ids = np.flatnonzero(eligible & ((a>=0)|(b>=0)))
        self.ids = ids
        self.root = pymatching.Matching()
        self.fixed = pymatching.Matching()
        # Densely numbered fault IDs track the exact original edges in the first solution.
        self.root.ensure_num_fault_ids(len(ids))
        private = k+1
        cut_rows,cut_cols,out_rows = [],[],[]
        carry_rows,carry_cols = [],[]
        ends = []
        for e,idx in enumerate(ids):
            i,j = a[idx],b[idx]
            w = g.weight[idx]
            if g.right[idx] < 0:
                if g.logical[idx]:
                    self.root.add_edge(i,k,weight=w,fault_ids={e})
                    self.fixed.add_edge(i,k,weight=w)
                else:
                    self.root.add_boundary_edge(i,weight=w,fault_ids={e})
                    self.fixed.add_boundary_edge(i,weight=w)
            elif i >= 0 and j >= 0:
                self.root.add_edge(i,j,weight=w,fault_ids={e})
                self.fixed.add_edge(i,j,weight=w)
            else:
                inside = max(i,j)
                outside = g.right[idx] if i>=0 else g.left[idx]
                self.root.add_edge(inside,private,weight=w,fault_ids={e})
                private += 1
                cut_rows.append(inside)
                out_rows.append(outside)
                cut_cols.append(e)
            if committed[g.left[idx]] or (g.right[idx]>=0 and committed[g.right[idx]]):
                ends.append(idx)
                if g.right[idx]>=0:
                    for target in (g.left[idx],g.right[idx]):
                        if not committed[target]:
                            carry_rows.append(target)
                            carry_cols.append(e)
        self.root.set_boundary_nodes(set(range(k,private)))
        self.ends = ends
        self.width = private
        self.inside = incidence(cut_rows,cut_cols,k,len(ids))
        self.outside = incidence(out_rows,cut_cols,g.n,len(ids))
        self.carry = incidence(carry_rows,carry_cols,g.n,len(ids))
        self.cut_cols = np.array(cut_cols,dtype=int)
        self.cut_weight = g.weight[ids[self.cut_cols]]
        self.logical = g.logical[ids]

    def class_costs(self, visible):
        rows = np.zeros((2*len(visible),len(self.nodes)+1),np.uint8)
        rows[:,:-1] = np.repeat(visible,2,axis=0)
        rows[1::2,-1] = 1
        return self.fixed.decode_batch(rows,return_weights=True)[1].reshape(-1,2)

    def solve(self, visible):
        raw = np.zeros((len(visible),self.width),np.uint8)
        raw[:,:len(self.nodes)] = visible
        packed,root_weight = self.root.decode_batch(raw,return_weights=True,bit_packed_predictions=True)
        edges = np.unpackbits(packed,axis=1,count=len(self.ids),bitorder='little')
        residual = visible ^ ((self.inside @ edges.T).T & 1)
        costs = self.class_costs(residual)
        root_class = edges[:,self.logical].sum(axis=1).astype(np.uint8) & 1
        selected_cost = edges[:,self.cut_cols] @ self.cut_weight
        np.testing.assert_allclose(costs[np.arange(len(edges)),root_class]+selected_cost,
                                   root_weight,rtol=2e-6,atol=5e-5)
        return abs(costs[:,0]-costs[:,1]),edges,root_weight
