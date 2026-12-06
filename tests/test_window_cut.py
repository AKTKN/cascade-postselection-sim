"""Brute-force checks of the two boundary constraints using actual edge subsets."""
from itertools import product

import numpy as np
import stim

from research.surface_window.window_cut import Cut,NativeGraph


def test_anchored_edges_and_fixed_hidden_parity():
    dem = stim.DetectorErrorModel("""
        error(.10) D0
        error(.12) D0 D2
        error(.09) D1 D2
        error(.08) D1 L0
        error(.035) D0 D1
        error(.04) D2 L0
    """)
    g = NativeGraph(dem)
    ids = np.arange(len(g.left))
    all_edges = np.array(list(product([0,1], repeat=len(ids))),np.uint8)
    syn = np.column_stack([all_edges[:,(g.left==i)|(g.right==i)].sum(1)%2 for i in range(g.n)])
    log = all_edges[:,g.logical].sum(1)%2
    energy = all_edges @ g.weight
    allow = np.ones(len(ids),bool)
    core = np.array([True,True,False])
    cut = Cut(g,[0,1],core,allow)
    full = Cut(g,np.arange(g.n),np.ones(g.n,bool),allow)
    visible = np.array(list(product([0,1],repeat=2)),np.uint8)
    gaps,root,minimum = cut.solve(visible)
    outside_only = ~np.isin(ids,cut.ids)
    crosses = core[g.left] & (g.right==2) | (g.left==2) & np.isin(g.right,[0,1])
    tightened = False
    for i,v in enumerate(visible):
        mask = np.all(syn[:,:2]==v,axis=1)
        np.testing.assert_allclose(minimum[i],energy[mask].min(),atol=2e-6)
        root_edges = np.zeros(len(ids),np.uint8)
        root_edges[cut.ids] = root[i]
        anchored = mask & np.all(all_edges[:,crosses]==root_edges[crosses],axis=1) & ~all_edges[:,outside_only].any(1)
        expected = [energy[anchored & (log==k)].min() for k in range(2)]
        np.testing.assert_allclose(gaps[i],abs(expected[0]-expected[1]),atol=2e-6)
        h = int(root_edges[crosses].sum()%2)
        parity = mask & (syn[:,2]==h)
        costs = full.class_costs(np.array([[*v,h]],np.uint8))[0]
        np.testing.assert_allclose(costs,[energy[parity & (log==k)].min() for k in range(2)],atol=2e-6)
        tightened |= gaps[i] > abs(costs[0]-costs[1])+1e-4
    assert tightened
