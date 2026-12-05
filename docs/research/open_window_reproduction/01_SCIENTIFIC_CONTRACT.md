# Scientific contract

## 1. Physical endpoint and observations

A catalog-backed memory circuit and an explicitly identified terminal diagnostic define a joint physical distribution. Let `E` be a binary fault vector in a declared independent-mechanism DEM model, `A` its detector matrix, and `B` its logical-observable matrix. In binary arithmetic:

\[
V=A_v E,\qquad H=A_h E,\qquad O=B E.
\]

`V` contains only detectors whose full measurement dependencies are available at the decision. `H` contains the rest of the diagnostic detector rows. `O` is the native raw logical observable vector, not the output of a decoder. Use the full physical circuit/strict raw DEM to sample, and then project detector columns. A decoder's approximate DEM, selected detector rows, and constraint augmentation are separate inference models; they do not redefine physical truth. X/Z sector filtering is also distinct from the temporal visibility partition. Record ordered full IDs, projected IDs, hidden IDs, observable IDs, basis and parity convention. Never infer availability from a round coordinate alone where a parity spans the cutoff. Do not expose the unavailable terminal observation by filling hidden bits with their actual values or using sample-specific oracle weights in open features.

Keep two separate experiments:

- `endpoint_sweep`: generate a circuit ending immediately after L noisy rounds, then its specified terminal diagnostic. The target changes with L. This reproduces the historical experiment.
- `prefix_visibility`: hold the full physical circuit, diagnostic and target fixed, vary the visible prefix. Additional future evolution remains in the target and its DEM. This isolates information availability, but is not the historical endpoint sweep. A prefix with many hidden future rounds is not equivalent to hiding only the terminal readout at L.

For a prepared state, a subsequent actual protocol may define another target. Do not use the historical Z-memory label as a demonstrated cultivation or Knill-ancilla output fidelity. No cultivation simulation in this milestone.

## 2. Two distinct prediction tasks

A fixed downstream decoder D is fitted/configured without access to true O. It sees the complete diagnostic syndrome (v,h). Its predictions are in native observable order. Define

\[
R_D=O\oplus D(V,H),\qquad F_D=\mathbf1[R_D\ne0].
\]

For k=1, F is the single-bit error; for k>1, block failure is OR over the residual bits. Also retain each residual bit and per-observable counts, without assuming independence. For a stochastic decoder freeze the RNG protocol with absolute shot IDs or include its randomness in the target definition. A failed decode needs explicit status and a declared erasure policy; do not silently declare it correct or drop it.

`target: closed_decoder_failure` (main historical task): all acceptance methods rank the SAME fixed F_D. Their own hard decisions can be saved as diagnostics but may not alter F_D. The historical D is ordinary closed PyMatching MWPM on the archive's chosen matching model. A color/BB extension may choose another D, but this is a new target and all comparators within it must share that target.

`target: native_observable` (existing simulator task): a decoder predicts O from its declared view; its own residual and block error are evaluated. This is necessary for released Cascade reproduction and Wills-style joint decoding plus selection, but it is not equivalent to scoring a fixed downstream decoder. Retain current behavior and compare these tasks in separate tables. No comparison may change both acceptance score and target without a separate label.

For the first task,

\[
q_{open}(v)=P(F_D=1\mid V=v),\quad q_{closed}(v,h)=P(F_D=1\mid V=v,H=h),\quad q_{open}=E[q_{closed}\mid V].
\]

For a policy a(v) in [0,1] at acceptance alpha=E[a], the accepted LER is E[aF]/alpha. Fixed-coverage Bayes selection ranks q ascending with randomized ties. Physical BCE is strictly proper; minimizing it estimates q, not an individual fault or hidden syndrome. The excess population log loss is E[KL(Bern(q)||Bern(q_theta))]. The regret of equal-coverage acceptance under estimated q_theta is bounded by E|q_theta-q|/alpha, at most sqrt(excess BCE/2)/alpha.

The Bayes-optimal closed scorer can use every open policy and more information; its optimal risk-coverage frontier cannot be worse. The open neural method can nevertheless beat a **conventional closed minimum-weight gap** or imperfect learned closed scorer by accounting for degeneracy and model error. This is the intended research objective, not a claim to exceed the full-information optimum for the same F and physical shots. In small exact instances, compute Bayes frontiers to separate missing-information loss and estimator regret. Do not equate the raw closed gap with a calibrated posterior.

## 3. Gap formulation

On a declared model with independent binary mechanisms of priors p_j, let w_j=log((1-p_j)/p_j) and C(e)=w^T e. For a closed sector (v,h) and logical vector ell, define

\[
W_\ell(v,h)=\min_{e:A_v e=v,A_h e=h,Be=\ell}C(e).
\]

The exact class mass instead sums exp(-C(e)) over all feasible e, with a common normalization for independent mechanisms. If D predicts class ell_D(v,h), define success/failure sector costs as W_{ell_D} and min_{ell != ell_D} W_ell. Let Z_s and Z_f be the corresponding exact sums; the exact fixed-decoder open log odds is log(sum_h Z_s / sum_h Z_f). In the one-representative-per-class, then min-sum approximations it becomes approximately

\[
G_{open,D}(v)\simeq\min_h W_{fail}(v,h)-\min_h W_{success}(v,h).
\]

When D chooses the minimum-weight class, W_base=min_h W_-(v,h), and W_fail=W_-(v,h)+t_fail(v,h), where t_fail is the competing-class gap. This yields the user's min(w_alt+t_fail)-W_base expression. If D is approximate or reselects, do not equate its predicted class with the global minimum automatically. Distinguish joint open-class decoding (no H constraint) from eventual closed-decoder failure (whose label can depend on H). If a decoder works on graphified/merged mechanisms, the weights are model-specific; never compare absolute weights across different variable spaces without matching identities.

## 4. Primary metrics and calibration

Each score must declare direction (larger = safer, or smaller risk = safer), units, score validity, inference observation, associated decoder, and target ID. Convert to one canonical ranking direction internally without changing the native stored score. Freeze calibration and thresholds using validation only, evaluate on common unseen test records. Compare at matched nominal validation coverage and report realized test coverage; also use risk-coverage curves and a clearly labelled retrospective same-test-coverage descriptive comparison if needed. For historical case-control data use the original inverse inclusion weights, randomized ties in expectation, paired two-phase bootstrap, and simultaneous bounds for target certification. For ordinary unweighted samples use exact binomial intervals at fixed deterministic policies. Keep zero-error upper bounds. Do not rank estimates of zero by fabricated pseudocounts.

Report epsilon(alpha,L), normalized risk-coverage AUC, accepted failures, physical sample count, actual acceptance, paired CIs, calibration (NLL/Brier and reliability), wall times and solver-call/iteration counts. For positive supported estimates report Gamma=log10(epsilon_open/epsilon_closed_gap); mark undefined or use bounds at zero rather than inventing a ratio. Record uncertainty of estimates, not just point values. Compare block risks by block target and native logical bit risks separately for BB.
