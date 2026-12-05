# Open-window risk learning: target, training, and adaptive decisions

This note specifies the probability estimated in the experiment. It also gives population-level guarantees for the learning objective and a separate extension to adaptive measurement. Statements about optimality concern the stated statistical model and loss; empirical comparisons are reported in the experiment report.

## 1. Operational failure event

Fix a surface-code memory circuit, physical noise rate \(p\), an observation length \(L<d\), an ideal terminal readout immediately after the last syndrome-extraction round, and a deterministic reference decoder \(D\). The reference decoder is closed-boundary MWPM with the matching model used by the Caliper reference implementation. Its tie-breaking rule is fixed.

Write

\[
V\in\{0,1\}^{m_v},\qquad H\in\{0,1\}^{m_h},\qquad O\in\{0,1\}
\]

for the observed detector record, the additional terminal detector record, and the raw logical-observable flip, respectively. The terminal readout is used to define and evaluate the experiment; neither its detectors nor its observable are supplied to the open-window predictor. Define

\[
F=O\oplus D(V,H),\qquad q(v)=\Pr(F=1\mid V=v).
\tag{1}
\]

Thus the predictor estimates failure of the eventual reference recovery, conditional on information available at the open boundary. A local data error that flips the raw observable but is corrected by \(D\) has \(F=0\). This removes the dependence of the target on a raw logical representative that can overlap a correctable local error.

For fixed reference recovery, the post-selection risk is \(q(v)\), without replacing it by \(\min(q(v),1-q(v))\). The latter would describe a different protocol that applies an additional logical correction according to the learned predictor. All score comparisons in this experiment keep the reference recovery and failure event fixed.

The joint distribution gives

\[
q(v)=\sum_h b(h\mid v)r(v,h),\qquad
b(h\mid v)=\Pr(H=h\mid V=v),\qquad
r(v,h)=\Pr(F=1\mid V=v,H=h).
\tag{2}
\]

Knowing only \(b(h\mid v)\) is insufficient: the correlation of the hidden syndrome with decoder failure is also required. Conversely, a network can learn \(q(v)\) directly without explicitly constructing the hidden-syndrome distribution.

The terminal readout convention is part of Eq. (1). Here it adds no new faults. Extraction-circuit faults up to the end of round \(L\), including two-qubit, data, reset, and ancilla-measurement faults, remain present. A noisy terminal operation or a different continuation requires different training labels.

## 2. Relation to virtual gap and Caliper

Let \(W_o(v,h)\) be the minimum matching weight in raw-observable class \(o\). Within each hidden sector define

\[
W_-(v,h)=\min_o W_o(v,h),\quad
W_+(v,h)=\max_o W_o(v,h),\quad
D(v,h)=\arg\min_o W_o(v,h).
\tag{3}
\]

The open baseline chooses \(h_0\in\arg\min_h W_-(v,h)\). Its virtual gap and associated two-representative risk are

\[
G_{\rm virt}(v)=W_+(v,h_0)-W_-(v,h_0),\qquad
\widetilde q_{\rm virt}(v)=\frac{1}{1+e^{G_{\rm virt}(v)}}.
\tag{4}
\]

The approximation underlying the full hidden-sector sum is

\[
\widetilde q_{\rm sum}(v)=
\frac{\sum_h e^{-W_+(v,h)}}
{\sum_h[e^{-W_-(v,h)}+e^{-W_+(v,h)}]}.
\tag{5}
\]

Sorting the two logical classes separately in each hidden sector is essential for the event in Eq. (1): after the actual \(h\) is obtained, the reference decoder can choose a different raw-observable class. Caliper searches a subset of hidden sectors to approximate Eq. (5). Our small-code reference evaluates the same class minima exactly before reproducing the paper's sector search; it does not reproduce the authors' matching-update acceleration.

Equation (5) still replaces probability mass within each logical class by a minimum-weight representative, and the matching model can omit correlations retained by the physical sampler. Summing every hidden sector therefore does not make Eq. (5) an exact physical posterior. The neural predictor is trained on physical samples of the failure event in Eq. (1), so it can learn both intra-class degeneracy and deviations between the physical circuit and the matching model.

An elementary bound explains the role of hidden-syndrome uncertainty without identifying it with the final risk. If \(\widehat r_0\) approximates \(r(v,h_0)\), then

\[
|q(v)-\widehat r_0(v)|
\le [1-b(h_0\mid v)]
+b(h_0\mid v)|r(v,h_0)-\widehat r_0(v)|.
\tag{6}
\]

The first term is uncertainty outside the baseline hidden sector; the second is error inside that sector. A hidden-syndrome confidence alone cannot separate these contributions or determine the benefit of another measurement round. Equation (6) is an absolute-error bound and does not imply small relative error in a rare failure probability.

## 3. Direct risk learning and sufficient statistics

For a predictor \(q_\theta(v)\in(0,1)\), use the physical sampling distribution and the Bernoulli cross-entropy

\[
\mathcal L_{\rm risk}(\theta)
=\mathbb E[-F\log q_\theta(V)-(1-F)\log(1-q_\theta(V))].
\tag{7}
\]

Conditioning on \(V=v\) gives

\[
\mathcal L_{\rm risk}(\theta)-\mathcal L_{\rm risk}(q)
=\mathbb E_V\!\left[
D_{\rm KL}\bigl({\rm Bern}(q(V))\|{\rm Bern}(q_\theta(V))\bigr)
\right]\ge0.
\tag{8}
\]

Consequently the population minimizer is the desired open-window risk. The unobserved terminal syndrome is marginalized by the training distribution; it need not be supplied at inference.

For a small code, millions of samples can be aggregated. Let \(N_v\) denote the number of training shots with visible syndrome \(v\), and let \(K_v\) denote their number of failures. The empirical objective is exactly

\[
\widehat{\mathcal L}_{\rm risk}
=-\frac{1}{N}\sum_v
\left[K_v\log q_\theta(v)+(N_v-K_v)\log(1-q_\theta(v))\right],
\quad N=\sum_v N_v.
\tag{9}
\]

This equality concerns the empirical objective for a fixed forward map. Giving every distinct syndrome equal loss weight would instead learn under a different distribution. Batch normalization also needs attention: its batch statistics depend on how the distinct syndromes are sampled. Count-weighted loss with uniformly enumerated syndromes does not by itself reproduce shot-wise batch-normalization statistics. Physical-frequency resampling for normalization or an explicitly documented normalization scheme avoids conflating these two operations.

An empirical lookup predictor, for example \((K_v+1/2)/(N_v+1)\), is a useful small-state reference. It is not a scalable replacement for the CNN and its smoothing prior is not part of Eq. (9). Unseen or sparsely observed syndromes must not be assigned zero risk merely because no failure was observed.

If class reweighting uses weights \(a_1\) and \(a_0\) for failure and success, the population optimum obeys

\[
\operatorname{logit}q_{\rm weighted}(v)
=\operatorname{logit}q(v)+\log(a_1/a_0).
\tag{10}
\]

Therefore uncorrected class weighting is unsuitable when the output is interpreted as a failure probability. The present experiment can use naturally sampled count-weighted objectives. For importance sampling at a proposal noise distribution, the likelihood ratio must cover the full physical fault mechanism; clipping or self-normalizing it changes the finite-sample objective.

## 4. A joint hidden-syndrome and failure head

For the \(d=3\) experiment there are four hidden terminal checks. A 32-class head can represent

\[
p_\theta(h,f\mid v),\qquad h\in\{0,1\}^4,\ f\in\{0,1\}.
\]

Its two useful marginals are

\[
q_\theta(v)=\sum_h p_\theta(h,1\mid v),\qquad
b_\theta(h\mid v)=\sum_f p_\theta(h,f\mid v).
\tag{11}
\]

Train with multinomial negative log likelihood. If \(C_{v,h,f}\) are the joint training counts, this is

\[
\widehat{\mathcal L}_{\rm joint}
=-\frac1N\sum_{v,h,f}C_{v,h,f}\log p_\theta(h,f\mid v).
\tag{12}
\]

At population optimum this learns the joint posterior, including logical/hidden correlations. By the data-processing inequality,

\[
\mathbb E_V D_{\rm KL}({\rm Bern}(q(V))\|{\rm Bern}(q_\theta(V)))
\le
\mathbb E_V D_{\rm KL}(P(H,F\mid V)\|p_\theta(H,F\mid V)).
\tag{13}
\]

Thus the joint objective controls the marginal risk error, although a finite-capacity or incompletely optimized joint model need not outperform the direct head. Their comparison is an ablation, rather than an assumed advantage of latent-state modeling. A nonnegative additional marginal-risk loss preserves the common population optimum and can prioritize the task of interest during finite training.

The 32-class head uses the **post-recovery failure** \(F\), not merely the raw observable \(O\). It can therefore compute Eq. (11) without invoking a decoder once for every predicted hidden sector at inference. The head size grows as \(2^{m_h+1}\); this exact categorical construction is restricted to the small-code experiment. For larger codes, retain the direct risk head and optionally supervise local hidden-syndrome logits. Independent hidden-bit marginals must not be presented as the exact joint belief distribution.

## 5. What gap features and closed information can teach

Visible detector values, missing-versus-absent masks, spatial/check-type coordinates, and any baseline correction or virtual gap computed solely from \(v\) are valid inference features. These deterministic features can improve finite-data learning by providing an inductive bias, although they add no information to the full visible syndrome in the population Bayes problem.

The realized hidden syndrome, actual closed gap, and terminal observable are privileged training information. They are excluded from all open inference inputs. A closed teacher is valid for probability distillation when it estimates the same conditional failure event:

\[
r(v,h)=\Pr(F=1\mid v,h)
\quad\Longrightarrow\quad
\mathbb E[r(V,H)\mid V=v]=q(v).
\tag{14}
\]

Cross-entropy with such a probabilistic teacher therefore has the same population minimizer as Eq. (7). A raw closed gap is not this probability. In particular, regressing its conditional mean and then applying a sigmoid generally fails because

\[
\mathbb E[(1+e^{G_C})^{-1}\mid v]
\ne (1+e^{\mathbb E[G_C\mid v]})^{-1}.
\]

The gap-to-probability relation can additionally have entropy and model-mismatch errors. For this experiment, physical failure labels and the joint hidden/failure counts provide the main supervision; gap features and auxiliary targets are ablations.

A finite window does not require a recurrent state. A Cascade-inspired spatial/temporal CNN can embed observed and unobserved positions separately, retain the hidden boundary as a learned latent feature layer, pool observed times and the last observed slice, and produce the direct or joint head. Fine-tuning must optimize the changed open-input distribution and changed risk target. A closed observable-prediction head can initialize shared features, but it is not already a failure-prediction head.

For a stream or several successive decisions, a recurrent state can amortize computation. It does not remove the need to define the terminal risk and to train under the same observation rule. This is the relevant distinction between finite-window learning here and the streaming architecture of Rapids.

## 6. Optimal post-selection at a fixed acceptance fraction

Allow a randomized acceptance function \(A(v)\in[0,1]\) to handle ties, and impose \(\mathbb E A(V)=a>0\). The accepted logical error rate is

\[
\epsilon(A)=\frac{\mathbb E[q(V)A(V)]}{a}.
\tag{15}
\]

The minimizer accepts the lowest values of \(q(v)\), with randomization at the threshold if necessary. This follows by transferring acceptance probability from any higher-risk syndrome to a lower-risk syndrome of the same probability mass. It establishes the target ranking independently of a particular neural architecture.

Let \(A_\theta\) be the analogous threshold policy for \(q_\theta\), with the same acceptance fraction, and let \(A_*\) be optimal for \(q\). Since \(A_\theta\) minimizes \(\mathbb E[q_\theta A]\),

\[
0\le\epsilon(A_\theta)-\epsilon(A_*)
\le\frac{\mathbb E|q(V)-q_\theta(V)|}{a}
\le\frac{1}{a}\sqrt{\frac{\mathcal L_{\rm risk}(\theta)-\mathcal L_{\rm risk}(q)}{2}}.
\tag{16}
\]

The last step uses Pinsker's inequality and Jensen's inequality, with natural logarithms. Combining Eqs. (13) and (16) gives the analogous bound from excess joint negative log likelihood. These are population statements. They explain why calibrated risk learning is aligned with post-selection, but do not assert finite-data superiority over Caliper. That comparison requires held-out risk–acceptance curves.

For a fixed target error rate, thresholds are selected using validation data and then frozen. Model and threshold selection do not use the held-out test outcomes. Scores with ties use the same documented tie convention. Paired uncertainty calculations resample the same test shots, or equivalently joint histogram cells, for every method. Zero observed failures are reported with a finite upper confidence bound.

## 7. Exact small-code posterior audit

For the Clifford circuit with Pauli noise, use the full, undecomposed Stim detector-error model. Write each independent model mechanism as a binary random variable \(X_j\) with probability \(p_j\), and its full detector/observable signature as \(a_j\). The complete output bit vector is

\[
Z=\bigoplus_j X_j a_j.
\]

For a binary character \(u\),

\[
\phi(u)=\mathbb E[(-1)^{u\cdot Z}]
=\prod_j[1-p_j+p_j(-1)^{u\cdot a_j}].
\tag{17}
\]

The inverse Walsh–Hadamard transform gives

\[
\Pr(Z=z)=2^{-n}\sum_u(-1)^{u\cdot z}\phi(u).
\tag{18}
\]

For \(d=3,L=2\), \(n=m_v+m_h+1=17\), so the transform has only \(2^{17}\) entries. All components within one correlated model instruction belong to the same signature \(a_j\); they must not be sampled or transformed as independent faults. This computes the complete output distribution of the specified DEM, independently of the graphlike matching approximation. Applying Eq. (1) then gives exact \(P(v,h,F)\) and \(q(v)\) for auditing.

The learned model is trained on independent Monte Carlo counts. The exact posterior is a diagnostic/reference, not a hidden input or a training label in the reported Monte Carlo experiment. The audit separates three possible deficits: Caliper's representative/graph approximation, statistical learning error, and failure of the chosen CNN to fit the available training signal.

## 8. Extension to accept, discard, or remeasure

This section specifies an adaptive extension. It does not imply that a paired adaptive experiment has been run unless its results are present in the experiment report.

At round \(L\), let \(q_L(v)\) be the risk of accepting now under the specified terminal recovery. At the maximum round \(d\), the policy can only accept or discard. For a finite stopping problem with failure cost \(c_F\), discard cost \(c_D\), and additional-round cost \(c_R\), the action costs are

\[
Q_A(v)=c_F q_L(v),\qquad Q_D(v)=c_D,
\]

\[
Q_R(v)=c_R+\mathbb E[J_{L+1}(V_{L+1})\mid V_L=v],
\qquad J_L(v)=\min\{Q_A(v),Q_D(v),Q_R(v)\},
\tag{19}
\]

with \(J_d(v)=\min\{c_Fq_d(v),c_D\}\). The transition includes faults introduced by the extra round. A large current risk does not by itself imply that remeasurement is useful: the risk may be irreducible by subsequent information. Equation (19) evaluates whether the future observation and future acceptance decision justify their cost.

For a single continuation step, fit the future policy on training data, freeze it, and generate paired samples. If \(A_{L+1}(V_{L+1})\) is its acceptance indicator, the realized continuation cost is

\[
Z_R=c_R+A_{L+1}(V_{L+1})c_FF_{L+1}
+[1-A_{L+1}(V_{L+1})]c_D.
\tag{20}
\]

Regressing \(Z_R\) on \(V_L\) estimates the required conditional continuation value. Cross-fitting or separate data for the future policy prevents using its own training outcome as an optimistic target. Regressing only \(F_L-F_{L+1}\) omits the value of selecting according to the newly observed record.

Both labels must correspond to the same physical prefix. One valid construction for the Pauli-noise Z-memory experiment is an ideal nondestructive snapshot of the commuting Z stabilizers and logical Z at the checkpoint, followed by the real noisy extra round and final readout. At a completed extraction checkpoint these observables have definite values; such an ideal snapshot leaves the data state unchanged. Snapshot outcomes are used only to form the earlier hidden-syndrome and observable labels. They are excluded from the later visible record, and measurement-record offsets must be remapped. Destructively measuring every data qubit at the earlier checkpoint and then continuing would define a different experiment.

For learned costs with pointwise errors \(|\widehat Q_a(v)-Q_a(v)|\le\delta(v)\), choosing the minimum estimated action cost incurs at most \(2\delta(v)\) excess cost at that decision. With confidence intervals, an action is certified when its upper cost bound lies below every competing lower bound. This gives an operational meaning to uncertainty in the risk/continuation estimates; a hidden-sector gap is not required as a separate acceptance criterion.

If the objective is volume per accepted state rather than a fixed discard cost, let \(A\) be eventual acceptance, \(F\) eventual failure, and \(V_{\rm cost}\) total consumed volume. The constrained objective is

\[
\min_\pi \frac{\mathbb E_\pi V_{\rm cost}}{\Pr_\pi(A)}
\quad\text{subject to}\quad
\frac{\mathbb E_\pi[\mathbf1_A F]}{\Pr_\pi(A)}\le\epsilon.
\tag{21}
\]

For outer-loop parameters \(\rho\) and \(\lambda\ge0\), the corresponding stopping problem minimizes

\[
\mathbb E_\pi[V_{\rm cost}+\lambda\mathbf1_AF-(\rho+\lambda\epsilon)\mathbf1_A].
\tag{22}
\]

Its acceptance cost is \(\lambda(q_L(v)-\epsilon)-\rho\), discard cost is zero, and continuation adds physical volume before the next value function. This supplies a practical dynamic-programming or finite-state linear-programming route once transition and conditional-risk estimates are available. Reaching later checkpoints is a selected event, so evaluation must use complete histories or a state that retains the information used by earlier decisions.

## 9. Scope relative to prior work

The Caliper paper already explicitly proposes training neural confidence to predict eventual decoding failure using only the visible syndrome, with Caliper as a benchmark (main text, p. 5). Its Supplementary Section 6 also formulates adaptive accept/reject/continue decisions and volume per accepted state. Therefore visible-only neural risk prediction and these three actions are not new claims of this experiment. The concrete contribution evaluated here is the open-boundary input/label construction, direct versus joint hidden/failure supervision, gap-feature ablation, and a controlled empirical comparison to the Caliper estimator.

Graph Neural Post-selection predicts the success of a fixed MWPM or BP-LSD decoder from syndrome-derived features using binary cross-entropy; its surface-code experiments also use class weighting or importance sampling. This is the closest supervised failure-prediction baseline. Machine-learned Syndrome Post-selection instead classifies low- versus high-noise ensembles and combines that score with a logical-gap filter in an experiment. These results motivate testing information beyond a single gap, while Eq. (1) provides supervision directly aligned with the present open-window target.

### Primary sources

1. R. Mehta et al., *The Practical Cost of Magic State Cultivation*, arXiv:2610.06828v1, Eq. (1), Algorithm 1, main-text p. 5, and Supplementary Section 6. <https://arxiv.org/abs/2610.06828>
2. A. Gu, J. P. Bonilla Ataides, M. D. Lukin, and S. F. Yelin, *Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation* (Cascade), arXiv:2604.08358v1. Architecture references are audited separately in the source review. <https://arxiv.org/abs/2604.08358>
3. C. E. Jin, S. F. Yelin, and A. Gu, *Scaling classical hardware for accurate real-time quantum error correction* (Rapids), arXiv:2611.26447v1. Architecture references are audited separately in the source review. <https://arxiv.org/abs/2611.26447>
4. C. Carty, T. Noszko, J. Roffe, and R. Bondesan, *Graph Neural Post-selection for Quantum Error Correction*, arXiv:2610.00504, Sections III A, D, E and Appendix A, Table XV. <https://arxiv.org/abs/2610.00504>
5. T. Haug, A. Canabarro, and L. Aolita, *Machine-learned syndrome post-selection for reliable quantum error correction*, arXiv:2607.19563. <https://arxiv.org/abs/2607.19563>

Equations (6), (8)–(14), and (16)–(20) are derivations for the present setup. They should not be attributed to the architecture papers.
