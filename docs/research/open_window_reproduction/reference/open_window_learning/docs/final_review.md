# Independent scientific review of the final distance-11 experiment

This review covers the frozen `d11_joint32` model, `results/d11_final`, the M30 comparator, and the 25-million-shot final test population. It introduces no model, threshold, or training changes. Machine-readable checks are recorded in `docs/final_review_evidence.json`.

## Failure event, observations, and input separation

The implemented target is well defined:

\[
F_L=R_L(V_L,H_L)\mathbin{\oplus}O_L,
\qquad q_L(v)=P(F_L=1\mid V_L=v),
\]

where `R_L` is the fixed ordinary closed PyMatching decoder, `O_L` is the sampled logical observable, and `H_L` consists of detectors from the ideal terminal destructive Z measurement. The physical experiment is freshly initialized rotated surface-code Z memory at distance 11 and physical error parameter 0.005. Clifford, round-data, extraction-measurement, and reset noise remain present; only terminal data-measurement noise is removed. These definitions are implemented in `circuits.py` and `large_memory.py`. The label is decoder failure after the specified recovery, rather than an uncorrected observable flip.

Inference receives visible detector tokens and deterministic visible-only matching features: the estimated hidden pattern, virtual gap, and root weight. Actual hidden records are not passed to `predict_models` or the network forward call. The joint model uses the offline label `M=1{H_L != h0(V_L)}` only in its loss. Its two auxiliary logits represent `P(M=1 | F=0,V)` and `P(M=1 | F=1,V)`. This is a task-relevant summary of hidden uncertainty, not an explicit posterior over all 60 hidden bits. Balanced sampling changes `P(F|V)` but preserves `P(M|F,V)`; the prior-logit correction in the risk BCE and the uncorrected conditional auxiliary BCE are therefore consistent. Finite capacity and regularization make calibration an empirical property to measure.

## Data and frozen-model verification

The existing dataset audit replays the first 20,000-shot test shard at each window length. This review independently replays two nonoverlapping shards: task 17 of the independent seven-million-shot L2 extension and task 149 of the original L11 test. Across these 40,000 shots, the regenerated visible detectors, hidden detectors, logical observables, ordinary-decoder predictions, and failure labels agree exactly with the stored records. Open-input tokens remain identical when supplied hidden records are complemented. Each audited row receives only one additional ordinary solve, keeping the main label, score, and this audit at at most 32 instances.

All four checkpoint hashes match the frozen selection manifest. Its timestamp precedes the test prediction files checked by this review. The final test comprises 10M shots at L2 and 3M at each of L1, L4, L6, L8, and L11. The L2 extension was specified before test confidence-performance analysis. Other conditions retain byte-identical M30 selections and score caches. The source manifests retain circuit hashes, independent chunk seeds, shard identities, and selected-row mappings. No discrepancy was found between these provenance records and the independently replayed data.

## Two-phase estimation and uncertainty

Every physical failure is scored. Of the `N0` physical successes, `n0=20000` are selected uniformly without replacement. For a frozen acceptance probability `a_i`, the implementation estimates

\[
\widehat E=\sum_{i:F_i=1}a_i,
\qquad
\widehat A=\widehat E+\frac{N_0}{n_0}\sum_{i\in S_0}a_i,
\qquad
\widehat R=\frac{\widehat E}{\widehat A}.
\]

The totals use the correct inverse-inclusion weights. The risk is their ratio, not an unweighted calculation on the enriched sample. Every comparator uses the same selected rows. The paired population bootstrap applies common multipliers across policies, resamples the fully observed failure stratum, and normalizes success multipliers to a separately sampled population total. It therefore retains paired information and does not substitute the 20k scored-success sample size for the physical prevalence sample size. Bootstrap intervals are approximate population intervals. Fractional tie policies estimate expected randomized acceptance; they do not assert that fractional physical shots were observed.

Zero-event results receive nonzero conservative upper bounds. Target-LER certification uses bounded-sum Chernoff bounds and a Hoeffding success-acceptance bound, with a union bound over the 54 frozen `(L, target, selected-method)` policies. The validation bounds used for policy selection are pointwise; independent test certification is what protects the final selected policies. The broader risk-coverage comparison intervals are pointwise, not simultaneous across every plotted condition.

At L1 and the nominal 80% operating point, both methods accept the same two observed failures. The resulting paired bootstrap LER-ratio interval is unusually narrow because no failure discordance was observed; it does not constrain the incidence of unobserved discordant failure patterns. This low-count comparison should not be interpreted as precise evidence of equivalence.

## Verified primary result and comparison scope

The independently calculated primary result agrees with the final CSV. Both thresholds were frozen at a validation acceptance target of 80% for L2:

| Method | Test acceptance | Accepted failures | Accepted LER |
| --- | ---: | ---: | ---: |
| Joint32 | 0.8019892 | 62 | 7.73078e-6 |
| Budgeted Caliper B18/M30 | 0.7993923 | 89 | 1.11335e-5 |

The LER ratio is 0.694373, with paired 95% bootstrap interval `[0.537864, 0.888684]`. The LER-difference interval is `[-5.85515e-6, -1.16097e-6]`. The CNN has slightly higher measured acceptance, so this primary reduction is not obtained by accepting fewer test shots. The precise comparison is between thresholds selected for the same validation acceptance, rather than exactly equal test acceptance.

At the same nominal 80% target, the L4 ratio is 0.809601 with pointwise interval `[0.652872, 0.984364]`. L6 is inconclusive under its interval. At L8 and L11 the CNN has higher LER than M30. The supported gain is consequently a short-window, specified-parameter result, not uniform dominance over all L.

M30 is an independent implementation of the Caliper search structure, retaining B=18, b=6 and the paper's finite-sum score. Its local reconnections and exact matching refinements are restricted; 30 online calls plus one label call give 31. Unrefined cost estimates also affect the explored hidden set. The numerical audit of the M32-to-M30 change is in `results/caliper_callcap_validation`; it supports the reported budget comparison but is not an error bound relative to the authors' full algorithm. The original [MSC-data repository](https://github.com/rohanmehtagithub/MSC-data) still lists the Caliper implementation as forthcoming. A gain should therefore be stated against this documented B18/M30 variant.

## Interpretation of the minimum round count

Changing L changes the physical noise duration and the terminal event `F_L`, as well as the available observations. The tested family is not a fixed final event `F_d` observed through successively longer prefixes. Its minimum certified L cannot establish a measurement-fault-tolerance threshold proportional to distance, or isolate the disappearance of time-like ambiguity. Only one final distance and one physical error rate were tested.

The minimum table is also conditional on the one validation-selected target policy per L and on test precision. For target 1e-5, Joint32's minimum certified L is 2. Its L1 target policy nevertheless has point LER 3.587e-6 at acceptance 0.9293 and passes the pointwise upper bound; it misses the simultaneous bound narrowly. L2 has 10M test shots while L1 has 3M. Thus the table does not show that L1 is physically incapable of the target. The virtual-gap policy already certifies that target at L1 with acceptance 0.9089. The appropriate label is “minimum L with a simultaneously certified frozen target policy among the tested conditions.”

## Source attribution

The primary [Cascade paper](https://arxiv.org/html/2604.08358v1) and [Rapids paper](https://arxiv.org/html/2611.26447v1) were checked directly. This repository implements a new compact finite-window architecture; it does not reproduce their original checkpoints or Rapids' GRU/FPGA implementation. The [Caliper paper](https://arxiv.org/html/2610.06828v1) already proposes training neural confidence on visible syndrome to estimate eventual decoding failure and discusses adaptive escape. The concrete contribution demonstrated here is the implemented target, matching-conditioned neural architecture, training procedure, and measured short-window comparison, rather than that general neural-postselection proposal itself.

## Adaptive-policy extension

The adaptive experiment uses a separate test population of 3M shared trajectories, with endpoint labels `F_L` at L = 1, 2, 4, 6, 8, 11. Ideal commuting Z-check and logical-Z measurements supply offline endpoint labels without interrupting the noisy memory trajectory. The recorded circuit audit verifies that the projected independent XOR-noise channels agree with each corresponding standalone endpoint experiment, with maximum log-channel discrepancy below `9e-17`. A policy that accepts at endpoint `tau` is evaluated against `F_tau`; it is not scored against the final L11 label. All trajectories failing at any endpoint are retained, together with 100k uniformly sampled all-success trajectories. Thus every adaptive accepted failure is observed with unit weight.

The fitted policy minimizes the empirical penalized ratio

\[
\frac{C_0+E[R]+\lambda E[Aq_\tau(V_\tau)]}{P(A)}.
\]

The reported unpenalized resource measure is `(C0 + mean rounds)/acceptance`, charging preparation and measured rounds on discarded attempts as well. `C0=0` counts measurement rounds only. `C0=11` is a prospectively specified hypothetical preparation overhead in round equivalents; it adds no physical gates or faults and is not a measured cultivation cost. The binned transition model is fitted from training trajectories, while state representation and operating points are selected on validation data. Its Bellman solution is exact for that fitted finite-state model, rather than an optimality result for the full quantum belief process.

Immediate-only policies are included in the adaptive candidate family. This nesting correction was made after validation screening and before the first trajectory test policy-performance evaluation; the earlier validation-only freezes are retained in `results/d11_adaptive_pre_fallback_freeze_audit`. The final adaptive validation cost is no greater than the eligible immediate-only cost in every checked family and target. Four families, two scores times two overheads, each contribute 27 frozen target/group entries. The test risk bound allocates `0.05/108` to each entry, then divides that allocation across its numerator, stratum-prevalence, and acceptance bounds. Repeated policies make this union bound conservative. All entries and stopping outcomes were independently reconstructed from the cached arrays by `scripts/audit_adaptive_review.py`; metrics and bounds agree to relative error below `4.2e-13`, with no decoding calls.

For `C0=0`, the selected global adaptive policies have identical test stopping outcomes to the selected immediate-only policies at all three targets, for both neural and virtual scores. They perform no remeasurement. Therefore this objective provides a score-selection benefit, but no demonstrated benefit from remeasurement.

For the neural score at `C0=11` and target `3e-5`, adaptive remeasurement has acceptance 0.9982044, mean rounds 1.022057, remeasurement probability 0.0097716, and accepted LER `1.46931e-5`. Its simultaneous upper bound is `2.63189e-5`; the immediate comparator also satisfies the target, with bound `2.29144e-5`. Costs are 12.043683 versus 12.118417 round equivalents per accepted output, giving ratio 0.993833 with paired 95% interval `[0.993319, 0.994350]`. This is a certified same-target resource reduction of approximately 0.617% under the specified overhead model. The physical rounds per accepted output increase by approximately 1.39%; the total-cost reduction comes from avoiding discarded preparations.

At target `1e-5`, the `C0=11` neural adaptive policy has simultaneous upper bound `1.39710e-5`, whereas its immediate comparator has bound `9.46989e-6`. The virtual-score policies at this target likewise fail their simultaneous bounds. Their reported cost ratios are descriptive resource comparisons, not certified improvements subject to a common `1e-5` constraint. The final comparison files now carry explicit per-policy and both-policy certification flags. The adaptive calculation uses at most 18 online matching calls plus six offline endpoint labels per full trajectory, for a total of 24; policy evaluation and this independent audit use no additional decoding.
