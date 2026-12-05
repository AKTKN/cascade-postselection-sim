# Caliper reference with a bounded number of matching calls

This is an independent, budgeted implementation of the search structure in Mehta et al., *The practical cost of magic state cultivation*, arXiv:2610.06828v1, Algorithm 1 and Supplement §2. The authors' public MSC-data repository does not yet contain their Caliper implementation. The present implementation retains `B=18`, `b=6`, evaluation of every one-hidden-check neighbor, the paper's finite-sum score, and distance-based matching bounds. Its local reconnection search is restricted to direct shortest boundary paths and a configurable number of one-matched-pair reconnections. It is therefore identified as a **budgeted matching-update Caliper variant**, not as the official implementation.

## Matching model and class constraints

For the generated rotated surface-code Z-memory circuits, each graphlike DEM component marked by logical observable `L0` has at most one detector. Replace `L0` by an additional detector. The resulting graph remains graphlike and an ordinary MWPM solve now computes a correction at prescribed logical parity. The code checks this condition and rejects inputs that violate it.

Let `B0` be the unmarked spatial boundary and `B1` the added logical-parity node. When computing path distances, both are explicit vertices. A path from hidden check `u` to `B0` changes that check without changing logical parity; a path from `u` to `B1` changes both that check and logical parity. The usual open solve frees every hidden check and `B1`, without deleting physical graph edges or merging formerly distinct hidden endpoints.

The matching model treats graphlike decomposition components independently. Actual samples come from the full noisy Stim circuit and retain correlated physical-fault outcomes.

## Valid neighboring corrections and bounds

For a correction edge set `E` and modification `J`, the exact change of its weight is

\[
c_E(J)=\sum_{e\in J\setminus E}w_e-\sum_{e\in J\cap E}w_e.
\]

If `J` changes only hidden check `u` and logical parity `b`, then `E xor J` is a valid correction for the neighboring hidden assignment and the correspondingly changed logical class. The implementation constructs the following modifications:

1. A precomputed shortest `u`-to-`Bb` path.
2. A one-pair reconnection: a shortest path `u`-to-`a`, the currently matched correction path `a`-to-`c`, and a shortest path `c`-to-`Bb`, combined by edge-set XOR.

Candidate reconnections are ranked by their metric-closure cost, but their stored costs are computed from the actual XOR edge set. Path overlaps and cancellations are therefore included. Remaining closed cycles can be deleted while preserving all constrained parities; the implementation performs this reduction when decomposing a correction into matched paths.

Let `W_l(h)` denote the true minimum class cost, and suppose stored bounds satisfy

\[
L_\ell(h)\le W_\ell(h)\le U_\ell(h).
\]

For `h'=h xor e_u`, the boundary-path distances imply

\[
W_c(h')\ge
\max\{L_c(h)-d_0(u),\ L_{1-c}(h)-d_1(u),\ w_0^*\}.
\]

Indeed, a correction at `h'` can be extended by the corresponding boundary path to a correction at `h`, giving `W_c(h') >= W_c(h)-d0(u)` or `W_c(h') >= W_{1-c}(h)-d1(u)`. Each valid stored lower bound can replace the corresponding minimum on the right. Here `w0*` is the unrestricted open minimum. The implementation therefore updates

\[
L_c(h')\leftarrow\max\{L_c(h'),\ L_c(h)-d_0(u),\ L_{1-c}(h)-d_1(u),\ w_0^*\}.
\]

The candidate corrections give valid upper costs. Bounds from different parent sectors are intersected. An upper/lower equality certifies a class minimum up to numerical tolerance; otherwise selected sectors are refined using the class-constrained MWPM oracle.

The score uses sorted upper correction costs within each sector, as in the paper's Eq. S35:

\[
\widehat q(v)=
\frac{\sum_{h\in\mathcal S}e^{-\max(U_0(h),U_1(h))}}
{\sum_{h\in\mathcal S}\left[e^{-U_0(h)}+e^{-U_1(h)}\right]}.
\]

Both numerator and denominator are approximated. Thus the score is not itself a probability upper or lower bound, even though each stored class cost is the weight of a valid correction.

## Search and decoding budget

The root requires one open MWPM solve and one opposing-class solve. Additional exact solves are spent on competitive sectors popped from the frontier. The final default cap is 30 online decoding instances; a single ordinary closed-MWPM failure label then gives at most 31 instances per physical scored shot. The implementation rejects any configuration requiring 33 or more total instances. With two forced-class label solves, the same online cap of 30 gives a total of 32. Reaching the exact-solve cap does not terminate the `B=18` search: remaining expansions use the stored valid corrections and bounds.

The root virtual gap is consequently exact within the matching model, up to numerical weight quantization. The call cap affects the refinement of nonroot class costs. Those costs determine both the finite-sum terms and the queue ordering or admission of future candidates. Thus the cap can change the visited hidden-sector set as well as the costs assigned to that set. It does not merely perturb a score on a fixed exhaustive set of hidden sectors.

Every neighbor enters the finite-sum set even when it is not selected for further expansion. Up to ten bound-compatible non-increasing neighbors are admitted for expansions within three hidden flips of the root. The initial `b=6` exploration rule also admits the smallest estimated opposing-cost neighbor. All tie-breaking is deterministic. The implementation uses a compiled array-based search and retains a readable object-based reference for an equivalence audit.

The current hidden-sector ID representation supports at most 62 hidden checks. The present final experiments use distance 11, with 60 hidden checks. No hidden-sector enumeration is performed.

The following comparison separates the search specification from the two implementation approximations.

| Component | Paper-based implementation used here |
| --- | --- |
| Hidden-sector score, Eq. S35 | Sum both class representatives, sorting the two costs within each hidden sector |
| Search structure | `B=18`, `b=6`; evaluate every one-check neighbor; at most ten admitted non-increasing neighbors within three flips of the root |
| Distance bounds and valid updates | Retained using parity-specific boundary paths and exact XOR edge-set costs |
| Local matching-update search | Restricted to a direct path and two metric-ranked one-matched-pair reconnections for each source class and boundary; the paper's deeper partial-update engine is not reproduced |
| Exact matching refinements | Capped at 30 total online calls, including the two root calls |
| Official implementation | Not available in MSC-data at the time of this work; this is an independent implementation |

The local-update restriction applies even before the exact-solve cap is reached. Reported comparisons therefore concern this stated budgeted variant. The source specification is [Algorithm 1 and Supplement §2 of arXiv:2610.06828v1](https://arxiv.org/html/2610.06828v1); repository availability is recorded against [MSC-data](https://github.com/rohanmehtagithub/MSC-data).

## Audit and performance

`tests/test_caliper_large.py` checks stored correction syndromes, logical parities, exact physical correction costs, lower/upper bounds against full small-code class tables, rejection of configurations requiring 33 total instances, and agreement between the optimized and readable searches. `tests/test_casecontrol.py` also checks that resuming cannot silently reuse an old cache that violates this limit.

The additional audit in `results/caliper_large_audit.json` used 201 distinct distance-3 visible strings. All corrections had the required complete syndrome and logical parity. Differences between bound costs and PyMatching's reported weights were below 6.1e-7, consistent with the solver's weight quantization. The largest absolute log-risk difference from the full 16-hidden-sector minimum-representative sum was approximately 1.8e-4 in this audit. This small-code control checks implementation fidelity; it does not exhaust the distance-11 hidden space.

`results/caliper_large_d11_spot_audit.json` tests 40 independently generated distance-11 cases at `L=2` and `L=8`. Each case uses 20 online calls followed by exact evaluation of both classes in six uncertified sectors with the smallest estimated opposing-class costs, for at most 32 total calls. In these probes, every lower bound was valid and every upper cost was valid within floating-point precision. The largest upper-cost excess was 5.560 natural-log weight units. Refining the six sectors changed the finite-sum risk by a median factor of 1 and by a largest factor of approximately 1.242. This is a sensitivity check on selected sectors of these cases; it does not bound the omitted-sector mass or the error of the final 30-call search.

The recorded `exact_class_fraction` is a certification rate: it counts class costs proved optimal by upper/lower agreement or evaluated by an exact class-constrained solve. It is not the fraction of stored costs that happen to equal the true minimum. Uncertified upper costs can also be exact. The approximately 1.6–1.8% rates in the timing pilot therefore quantify certificates over the roughly two thousand evaluated class costs, rather than a measured fraction of inaccurate costs.

`results/caliper_large_performance.json` records the historical 32-online-call distance-11 timing pilot by window length. Timing includes the online search and matching calls; compiled-kernel warmup is excluded from its per-shot measurements. The final 30-call runs are recorded in `results/d11_casecontrol_valid_m30` and `results/d11_casecontrol_test_m30`. `casecontrol.py` records full wall-clock time, including worker startup, separately.

## Call-cap revision and validation sensitivity

The development runs allowed 32 online calls and one label call, giving 33 total. The requested limit was subsequently enforced as strictly fewer than 33; the final comparator uses 30 online calls and one label call. Historical M32 files retain their original metadata. M30 results were recomputed on byte-identical selected samples, without drawing new physical shots or changing the hidden-sector search parameters.

`results/caliper_callcap_validation/report.json` compares M30 with M32 using validation data only. The root hidden assignment, virtual gap and root weight are identical for every compared row. The physical-weighted median absolute change in log risk is zero at every window length; its 95th percentile is at most 0.0593. The maximum observed absolute change is 8.289, so average score stability does not exclude individual outliers. At the same 80% or 90% weighted acceptance, the difference in accepted failures is between -2 and +5 per one-million-shot validation set, and the resulting LER difference is between -2.22e-6 and +5.56e-6. These are validation sensitivity estimates, not a test-set comparison or a bound on approximation error.

## Two-phase outcome-stratified evaluation

The expensive confidence comparator is evaluated on every physical failure and a uniform sample without replacement of physical successes. If the first-phase dataset contains `N1` failures and `N0` successes and `n0` successes are scored, the inclusion probabilities are `1` and `n0/N0`; their inverse weights are stored per selected shot.

Selection uses the offline label only to choose the second-phase statistical sample. Confidence inference receives only `visible_packed`. Hidden syndrome, failure label, inclusion weight and sampling-stratum membership are not decoder inputs. Every neural comparator is evaluated on the same selected rows with the same weights. Thresholds are selected on independent validation data and frozen before test evaluation. The metadata records source row identifiers, stratum totals, sampling fractions and the without-replacement finite-population correction needed for uncertainty estimates.
