# Large-code finite-window learning and evaluation

## Probability and physical endpoint

For each window length \(L\), the circuit is a noisy rotated surface-code Z-memory experiment followed immediately by ideal terminal data readout. The predictor receives only the preceding detector record \(V_L\). Its label is

\[
F_L=O_L\oplus D_L(V_L,H_L),\qquad
q_L(v)=P(F_L=1\mid V_L=v),
\]

where \(D_L\) is the fixed ordinary closed MWPM decoder and \(H_L\) comprises the terminal detectors. Circuit-level Pauli faults throughout syndrome extraction remain present. Ideal terminal readout adds no further faults.

Varying \(L\) changes both the observed history and the physical duration of this experiment. Consequently \(F_L\) is a different stopping-horizon event for each \(L\), and longer measurement need not reduce its conditional risk. An information-only comparison would instead fix a common final event \(F_d\) and estimate \(P(F_d=1\mid V_L)\). These two experiments must not be identified. The fixed-L cost frontier uses the stopping-horizon labels; an adaptive experiment requires coupled labels and observations from one physical trajectory.

## Finite-window network

`TimeChannelCNN` is a new finite-window extension, not an implementation or checkpoint of Cascade or Rapids. It accepts every observed temporal bit separately. For a maximum horizon \(L_{\max}=d\), it right-aligns the observed history and constructs

\[
2L_{\max}+4
\]

input planes: one signed detector-value and one observation-mask plane per temporal age, two spatial check-type planes, and two planes marking unobserved terminal checks. An observed zero has a different representation from an absent observation. Actual terminal syndrome values are rejected by the encoder.

A learned \(1\times1\) projection mixes time channels, followed by six spatial convolutional bottleneck blocks. A \(2\times2\) check-to-data projection feeds logical-support and global spatial pooling. Known \(\log[p/(1-p)]\) and \(L/d\) are additional inputs. Spatial kernel size three and six blocks give a spatial receptive-field width of thirteen sites; temporal information is mixed in the first projection. Group normalization avoids dependence on the minibatch's success/failure proportion.

The virtual-residual variant additionally receives the virtual gap, the open decoder's correction weight, and its inferred boundary syndrome. These are deterministic functions of the visible record. Its initial logit is a calibrated virtual-gap logit; a zero-initialized CNN residual learns corrections to it. Estimated boundary bits are a separate spatial feature plane, not substitutions for measured terminal data. Independent use of this variant requires three virtual-prior matching calls; a pure temporal-channel CNN requires none.

## Rare-event supervision

Uniform training encounters too few failures at the shortest windows. For each condition \((d,L,p)\), estimate the physical failure prior from all naturally sampled training shots:

\[
\pi_L=\frac{N_{L,1}}{N_{L,0}+N_{L,1}}.
\]

The final training phase draws successes and failures in equal proportions within a condition. Conditional record distributions \(P(v\mid F=f)\) are unchanged. If \(Q\) denotes this balanced training distribution, then

\[
\operatorname{logit}Q(F=1\mid v)
=\operatorname{logit}P(F=1\mid v)-\operatorname{logit}\pi_L.
\]

Let the network output \(g_\theta(v,L,p)\), interpreted as the physical logit. Train with

\[
\mathcal L_L=
E_Q\!\left[
\operatorname{BCEWithLogits}
\bigl(g_\theta(V,L,p)-\operatorname{logit}\pi_L,F\bigr)
\right].
\]

Its population minimizer has \(\sigma(g_\theta(v,L,p))=q_L(v)\). The deployed output therefore needs no additional prior correction. The prior must come from the full natural sample, not the balanced minibatch. Separate independently generated training roots with the same condition are combined by their shot and failure counts.

For optional hidden-bit auxiliary training, a balanced example has importance weight \(2\pi_L\) if it is a failure and \(2(1-\pi_L)\) if it is a success. Applying these weights to the auxiliary loss preserves its physical hidden-bit posterior target. Without this correction, the hidden auxiliary would describe the artificial balanced population.

Closed-gap probabilities are optional privileged initialization targets. A positive-slope affine logit calibration of the closed gap is fit using training data only, and its output supplies soft pretraining labels. The final true-failure phase resets the optimizer and sets the closed-teacher loss weight to zero. Thus a representative-weight approximation is not imposed as the final ground truth. Neither hidden measurements nor closed gaps appear in the inference inputs.

## CPU and storage bounds

The physical data are stored as compressed packed shards. Training constructs memory-mapped packed arrays and indexes positive shots; it never unpacks the complete data volume. Each minibatch has one window length, so a single shared network can train across variable-length windows without padding the physical token tensor beyond that batch's horizon. Conditions are cycled uniformly.

Pure-CNN training and prediction run no decoder. The physical ordinary label requires one closed MWPM call per generated shot. Closed-gap teacher datasets use separate class-constrained calls. The final budgeted Caliper reference uses up to 30 online matching solves per scored shot, in addition to its one precomputed physical-label solve, for a total of 31. Historical M32 caches are retained as development artifacts; final comparisons use the separately generated M30 caches. Neural comparisons reuse cached visible-only root features where applicable, and do not add decoder calls to the Caliper evaluation budget.

## Two-phase held-out evaluation

For each validation or test condition, first generate \(N\) physical shots and determine their ordinary closed-decoder failures. Let \(N_1\) be the total failures and \(N_0=N-N_1\). Score all \(N_1\) failures and a simple random sample of \(n_0\) successes. The inverse-inclusion weights are

\[
w_i=\begin{cases}
1,&F_i=1,\\
N_0/n_0,&F_i=0.
\end{cases}
\]

For a fixed acceptance probability \(A_i\in[0,1]\), estimate

\[
\widehat a=\frac1N\sum_iw_iA_i,
\qquad
\widehat\epsilon=\frac{\sum_iw_iA_iF_i}{\sum_iw_iA_i}.
\]

All methods receive exactly the same selected visible records. The label controls sampling only; it is not passed to the decoder or network. Scores and predictions preserve the original selected-row ordering. Full physical failure prevalence is known with the precision of \(N\) shots, even though only \(n_0\) successes receive expensive confidence scores.

The architecture-selection objective is the mean across window lengths of validation accepted-LER area over acceptance fractions 0.70–0.95, divided by that length's physical validation failure prior. This prevents the longest, highest-error windows from dominating the choice solely because their error rates are larger. Training checkpoints analogously use mean prior-normalized validation BCE. These positive per-condition weights do not change the population conditional-probability optimum.

Each method also receives a validation-only affine logit calibration with positive slope. Calibration changes the reported probability scale, not the ranking. Acceptance thresholds use raw logits rounded to eight decimal places; a boundary tie group is accepted uniformly at the fraction needed for the validation target yield. Models, their file hashes, calibration parameters, and thresholds are frozen before test scores are read. `--freeze-only` and `--resume` implement this separation explicitly.

For paired uncertainty, physical failure cases receive common independent Poisson(1) weights. The scored-success bootstrap weights are normalized in each replicate to an independent \(N_0^{(b)}\sim\operatorname{Poisson}(N_0)\). The same replicate is used for every method. This preserves the precision of the physical failure prevalence while incorporating uncertainty in the success subsample. Applying a finite-population correction alone would condition on the realized full dataset and omit its physical Monte Carlo variation; the reported intervals target the underlying population risk.

## Fixed-error frontiers and minimum length

At fixed \(L\), every attempt consumes \(L\) rounds, including rejected attempts. The reported cost is

\[
C_L=\frac{L}{a_L}
\]

rounds per accepted output. All-reject policies have infinite cost and are excluded. A fixed preparation cost \(c\), if included in a different experiment, would replace this expression by \((c+L)/a_L\).

For each error target, validation chooses the largest yield among a predefined grid whose nominal conservative upper risk estimate is below the target. This is a selection rule; independent test data determine whether the frozen policy is certified. The report includes both the test point estimate and its uncertainty, rather than treating zero observed failures as zero risk.

The supplementary certification bound also covers randomized score ties. For each physical shot, \(X_i=F_iA_i\in[0,1]\). If \(K=\sum_iX_i\) is observed, a lower-tail Chernoff inequality gives an upper confidence bound \(\mu_+\) on its mean, defined by

\[
\mu_+-K-K\log(\mu_+/K)=\log(1/\alpha)
\]

for \(K>0\), and \(\mu_+=\log(1/\alpha)\) for \(K=0\). The same bound applies to total physical failures. A Hoeffding bound on the simple-random-success sample lower-bounds success-conditional acceptance. Combining the accepted-failure upper bound with a population-acceptance lower bound gives a conservative conditional-LER upper bound. The confidence budget is divided among these components and across the reported window/target/method family.

Consequently a reported minimum certified \(L\) refers to a nonzero-yield policy satisfying the common error target with the specified independent-test confidence control. It is distinct from the window that minimizes \(L/a_L\); both are tabulated. Comparisons refer to \(F_L\) at each stopping horizon and do not by themselves establish a universal round-count threshold proportional to distance.

## Adaptive extension

An adaptive policy needs coupled \((V_L,F_L)\) values from a single physical trajectory. Separate fixed-L Monte Carlo datasets do not identify the joint transition distribution. Given such trajectories, a policy can compare acceptance, rejection, and the expected value of another round, including additional physical faults and the future acceptance decision. If a reduced state such as a binned risk score is used for dynamic programming, its Markov approximation is part of the model. Held-out trajectory evaluation determines the policy's achieved cost and accepted LER without asserting exact POMDP optimality.
