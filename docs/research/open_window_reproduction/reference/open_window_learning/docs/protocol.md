# Experimental protocol

The input is the nondestructive detector history V_L. The target is
F_L = O_L XOR D_L(V_L,H_L), the failure of a fixed closed MWPM decoder after
an offline ideal terminal recovery. Neither H_L nor the actual terminal
observable enters the neural input. This is a rotated surface-code Z-memory
benchmark with Stim circuit-level depolarization, data noise per round,
measurement flips and reset flips all at probability p. Only final data
readout noise is removed. It is not a cultivation circuit.

The final code size is d=11, with L in {1,2,4,6,8,11}, p=0.005. Earlier d=3
and d=5 experiments are implementation/definition audits, not evidence for
large-code superiority. Initial state, noise and physical instruction prefixes
are identical across L. Changing L changes both information and exposure to
noise. Adaptive evaluation uses a common trajectory and the label at the
endpoint actually selected by the policy. Its objective is E[rounds]/P(accept)
subject to accepted LER, not initial L alone. The target grid is 1e-4, 3e-5,
1e-5, with finite statistical intervals.

Train, validation and test use independent physical seeds. Chunk seeds are
assigned before multiprocessing, independently of worker scheduling.
Closed-gap probabilities are privileged training targets, not inference inputs.
Final supervised fine-tuning uses actual failure labels and zero teacher loss.
Class-balanced sampling is corrected using the physical prior within each L.
Model selection and thresholds use validation, then freeze before test.

Large Caliper comparisons use two-phase sampling: all physical failures plus
a uniform sample of successes, with known inverse inclusion probabilities.
CNN and Caliper are compared on the same weighted records. Actual physical
shot counts and numbers scored by Caliper are reported separately.

Ordinary large-code labeling costs one MWPM instance per shot. The independent
Caliper matching-update implementation retains b=6, B=18 and all one-bit hidden
neighbors, while capping exact online MWPM calls at30. Thus label plus score
uses at most31 instances, respecting the requirement to avoid33 or more.
The historical M32 audit used33 including the label and is not the final
comparator. Both score caches are preserved with their actual call counts.
It is not the authors' unreleased executable.
Pure neural inference requires no MWPM call. Adaptive multi-endpoint samples
use six offline closed decodes total. Ideal commuting MPPs produce labels
without entering visible inputs; projected DEM channel identities certify
each endpoint marginal.

Before any test risk--coverage results are examined, the primary short-window
comparison is designated as d=11, L=2, p=.005 at a validation acceptance
target of80%. L=4 at80% is a secondary condition. The full L/acceptance curves
are also reported, with pointwise paired intervals; cells in an exploratory
heatmap are not interpreted as simultaneous tests.
Because validation indicates only tens of accepted failures in3M primary
shots, the L=2 test is increased to10M before inspecting any test performance:
the original3M plus an independent7M sample with seed22400007. The other
five window conditions retain3M each, giving25M independent-window test
shots. The separate adaptive common-trajectory test remains3M.

Before adaptive test policy-performance evaluation, a preparation-overhead
sensitivity C0=11 round-equivalents was added prospectively, retaining the
original C0=0 condition. The objective becomes (C0+E[rounds])/P(accept).
Both score families and both C0 values were frozen before their policy test.
This is a hypothetical upstream cost, not a measured cultivation cost.
The validation candidate set was corrected before test to include immediate
stopping in the adaptive action family; superseded validation-only freezes
remain in the release. Adaptive test certification uses a union bound over
4 score/cost families x 3 targets x 9 displayed policy groups =108 entries.
Window test generation, label counts and baseline caches existed before the
freeze; model/policy choices did not inspect test score-label performance.

LER means failure probability per accepted shot, not per round. Score ties
receive randomized acceptance. Intervals account for pairing and two-phase
sampling. Zero failures yield an upper bound, not a zero-risk claim.

Caliper's minimum-representative model omits some physical X/Z correlations
and within-sector degeneracy. Neural gains may involve both; the small-code
information decomposition is not assumed to extrapolate to d=11. Hidden MAP
accuracy is not substituted for the marginal conditional failure probability.
