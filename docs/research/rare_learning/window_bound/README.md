# A physical-channel lower bound for visible-window post-selection

At distance 11, four rounds, physical error rate 0.005 and zero buffer, any rule that keeps 80% of shots using the visible syndrome has post-selected logical error rate at least **0.00062246119**. The predictor may also be chosen optimally from that syndrome. The result uses the corrected endpoint protocol with immediate noiseless destructive measurement and the default terminal projection. It applies to a fixed open prediction scored against the physical observable. Comparing it to a closed curve requires specifying the decoder used to define failure and the score used to select shots.

| Fraction of shots retained | Certified lower bound on post-selected LER |
|---:|---:|
| 50% | 0.00042772482 |
| 70% | 0.00044903142 |
| 75% | 0.00052645619 |
| 80% | **0.00062246119** |
| 85% | 0.00089410650 |
| 90% | 0.00447083019 |
| 95% | 0.01860878338 |
| 100% | 0.03449761853 |

## Distance and round count

The computation was repeated on each prepared physical circuit and each nonidentity retained alternative was independently injected again. In the larger codes we used the portion of the final visible layer with $y\le2$, $x\le22$, capped at 16 detectors. At each distance the selected terminal channels have the same distribution across these three window lengths. These are lower bounds from the retained portion of the boundary; a larger region could strengthen them.

| Distance | Window lengths | Physical sites | Checked alternatives per circuit | Pointwise LER floor | Lower bound at 80% coverage |
|---:|---|---:|---:|---:|---:|
| 11 | [4](strip.json), [6](d11_L6.json), [11](d11_L11.json) | 90 | 213 | 0.00042772482 | 0.00062246119 |
| 13 | [5](d13_L5.json), [7](d13_L7.json), [13](d13_L13.json) | 88 | 207 | 0.00038033291 | 0.00051744148 |
| 15 | [5](d15_L5.json), [8](d15_L8.json), [15](d15_L15.json) | 88 | 207 | 0.00038033291 | 0.00051744148 |

At distance 11 the retained strip contains 80 distinct pairs of physical sites with identical nonempty visible signature and opposite observable response, including 17 site-disjoint pairs. The larger-code substrips contain 72 such pairs including 15 site-disjoint pairs. The convolution uses the full joint channel, so these collisions can be counted without assuming overlapping pairs are independent.

## Which information the bound gives the predictor

The simulation's final extraction round contains 921 independent physical gate locations with a nontrivial visible or observable response. We keep the 90 locations for which every Pauli alternative affects only visible detectors 300–315 and the observable. This strip includes 26 locations having a logical response. Independence is across gate applications; every single- or two-qubit Pauli channel at one location retains its mutually exclusive alternatives and identity probability.

A genie reveals every other fault in the circuit, including its visible syndrome and observable contributions. The total visible syndrome and the revealed contribution determine the strip's visible signature $s$ by XOR. Clifford propagation also adds the revealed logical contribution by XOR. The physical strip faults are independent of the revealed faults, so conditional on all this information a predictor can err with probability no smaller than

$$q(s)=\frac{\min[p(s,0),p(s,1)]}{p(s,0)+p(s,1)}.$$

Here $p(s,o)$ is the joint strip distribution. We obtain it by XOR convolution over all 90 locations on $2^{17}$ states, including all orders of simultaneous faults. Two faults can cancel their visible syndrome while changing logical parity. Across all strip syndromes, the conditional error probability has a common certified floor of 0.00042772482. A visible-only rule can reproduce its original action after receiving the genie information, so the genie's best achievable risk lower-bounds the risk of that rule. Ordering conditional risks minimizes the error on a fixed retained fraction. [Franc, Prusa and Voracek, JMLR 2023](https://jmlr.org/papers/v24/21-0048.html)

## Verification of the 80% operating point

Let $A$ be a possibly randomized acceptance decision with $E[A]=\alpha$. For any $t\geq0$, $Aq+(1-A)t\geq\min(q,t)$. Therefore the post-selected LER is at least

$$\frac{\sum_s\min\big(p(s,0),p(s,1),t[p(s,0)+p(s,1)]\big)-(1-\alpha)t}{\alpha}.$$

At $\alpha=0.8$, the certificate uses $t=0.002739404743584164$. We read the probabilities of the serialized physical gates as exact rationals, normalize depolarizing alternatives within each location, enclose the complete probability table by rounding each nonnegative floating-point operation outward, and sum the lower contributions as exact rationals. The sums of the lower and upper masses are 0.9999999999999407 and 1.0000000000000597, respectively. The bound has no shot-sampling uncertainty.

We independently injected each of the 213 nonidentity alternatives into the otherwise ideal Clifford circuit. All 213 forward-propagated visible and observable signatures agreed with the backward Pauli sensitivities used in the calculation. The receipt lists the included gate locations, collision counts, circuit hash, thresholds and exact numerical results. [Calculation receipt](strip.json)

From the simulator checkout, run `source research/surface_window/env.sh` followed by `python research/surface_window/window_ambiguity.py --d 11 --length 4`. Set the distance and length to any of the reported combinations.


## Original circuit and closed-decoder failure

A separate experiment studied the original endpoint and the error of native closed MWPM against the physical observable. Its 16 visible and six hidden boundary checks span 4,194,304 strip syndrome states. We enumerated the mutually exclusive physical alternatives at all 89 included sites. The observable contribution is a deterministic parity of the 22 detector bits on this subspace. The linear relation was checked against all of the selected generators and against an independently sampled strip circuit.

We drew 32,768 independent pairs of a complementary circuit realization and a strip-visible signature. For each pair we evaluated all 64 hidden completions, for 2,097,152 conditional native decoder calls. For 32,682 pairs the native decoder succeeds for every supported completion. With this much revealed bulk information, the simultaneous one-sided 99% lower bound at 80% acceptance is zero. A smaller 52-site strip, fully integrated for each of 512 independent bulk draws, gave the same lower bound. These calculations leave the original closed-failure equivalence question open. [Full-strip results](original_full_strip.json) · [Smaller-strip check](original_strip.json)

The two optional original-circuit calculations use `python research/surface_window/window_ambiguity_original.py` and `python research/surface_window/window_ambiguity_original_full.py` after sourcing the same environment.
