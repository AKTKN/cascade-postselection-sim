# Sparse d=5 extension and bounded Caliper comparison

The d=3 reference can enumerate all hidden sectors within 32 class solves. At
d=5, there are 12 terminal Z checks and 4096 hidden patterns, so full enumeration
would require 8192 class solves for every visible syndrome. The extension uses
one Caliper expansion (`B=1`) and explicitly reports this budget in the baseline
name. It is an independent reimplementation with exact matching costs for the
selected candidates, not the original Caliper implementation or its full search.

## Root construction

Write the matching-model constraints as

\[
W_\ell(v,h)=\min_{e:Ae=v,\ Be=h,\ Ce=\ell}w(e).
\]

The existing class-constrained graph represents the logical parity C as one
additional detector node. The bounded implementation keeps this entire graph,
including its already combined parallel-edge weights, and marks the hidden
nodes and logical node as explicit boundaries. Therefore the open root obeys

\[
w_0=\min_{h,\ell} W_\ell(v,h).
\]

The decoder tracks the correction's parity at each newly freed node, giving
its h0 and logical parity. Removing hidden targets from a DEM before graph
construction could instead combine edges that represent different hidden
patterns; this implementation avoids that operation. The root tie convention
is PyMatching's deterministic correction, not lexicographic ordering of h.

## Candidate score and solve count

For m hidden checks, the candidate set is

\[
\mathcal H_1=\{h_0\}\cup\{h_0\oplus e_j:1\le j\le m\}.
\]

Both logical classes are solved independently in each candidate. Define
Wmin(v,h)=min(W0,W1) and Wmax(v,h)=max(W0,W1). The score used for postselection is

\[
q_{B=1}(v)=
\frac{\sum_{h\in\mathcal H_1}e^{-W_{\max}(v,h)}}
{\sum_{h\in\mathcal H_1}[e^{-W_0(v,h)}+e^{-W_1(v,h)}]}.
\]

The virtual gap is Wmax(v,h0)-Wmin(v,h0). The same two-class computation at the
actual hidden pattern defines the offline closed prediction and closed gap.
Equal class costs choose logical class 0, matching the d=3 label convention.

| Work | d=5 worst-case instances per physical shot |
|---|---:|
| Open root | 1 |
| Both classes at root and 12 one-bit neighbors | 26 |
| Actual hidden pattern, both classes, for offline labels | 2 |
| Total including offline labels | 29 |

If the actual pattern was already evaluated, its costs are reused. Identical
(v,h) pairs and repeated v also reuse cached results. The bound is per physical
shot: many shots with the same v can have different actual h, and their total
offline labeling work is not bounded by 29 solves for the whole group. No shot
requires more than 33 decoder instances.

`selected_class_weights` never allocates a full hidden-sector table. The normal
full-table interface is disabled for this oracle and raises an error if called.
The score normalizes the selected hidden sectors only and omits intra-class
degeneracy, as documented in the matching reference. The d=5 comparison should
therefore be labeled against **Caliper B=1**, not against full Caliper.

## Sparse dataset

Run from the repository directory:

```bash
PYTHONPATH=src .venv/bin/python -m openwindow.prepare_sparse \
  --distance 5 --rounds 2 --p 0.005 \
  --train-shots 2000000 --valid-shots 500000 --test-shots 5000000 \
  --chunk-shots 50000 --workers 4 \
  --output data/d5_l2_p005
```

The train split uses two actual-sector class solves only. Validation and test
also compute the online scores. Each split contains sorted uint64 visible IDs,
shot counts, failure counts, hidden-bit marginal counts, and sums of closed-gap
values and their squares. Evaluation splits add the online score arrays. There
is no array of size 2^36 or 2^60 and no allocation over all 4096 hidden sectors.

Task seeds depend on split and chunk index, independently of worker scheduling.
Spawned processes consume small chunks dynamically. Repeated visible scores
are compared across workers during merging. Actual decoder counts and timing
are recorded, including cache effects. Scalar fields in evaluation data derive
only from v; actual h and observable values enter only the offline targets.

## Verification performed

For all 4096 visible patterns of d=3,L=2,p=0.005, selected-sector costs agree
exactly with the full-table reference, and the open-root cost agrees exactly
with the global hidden/logical minimum. For d=5,L=2 and3, forced root costs
reproduce the open correction's weight. A 1000-shot pipeline check took
approximately 0.095 s and 0.219 s, respectively, on the current CPU environment.

A multiprocessing smoke dataset with 4000 training, 4000 validation and 8000 test
shots completed, preserved all counts, and produced identical repeated-visible
scores across workers. These checks establish implementation consistency; the
small smoke samples are not used to claim postselection performance.
