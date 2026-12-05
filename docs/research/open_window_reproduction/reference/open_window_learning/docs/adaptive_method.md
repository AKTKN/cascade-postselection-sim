# Empirical finite-window adaptive postselection

The deployed predictor estimates the failure probability of the specified
closed MWPM recovery, conditional only on visible detector records. At the
scheduled observation times \(L_j\in\{1,2,4,6,8,11\}\), write
\(q_j(v_j)=P(F_j=1\mid v_j)\). A fixed, validation-calibrated CNN approximates
this quantity. Its input contains neither the actual terminal syndrome nor
later visible records. The terminal syndrome is used only to define the
offline label \(F_j=O_j\oplus D_j(v_j,h_j)\).

## Restricted state and transition model

The empirical policy state is
\[
 s_j=(b_q(q_j(v_j)),b_c(c_j(v_j))),
\]
where \(c_j\) counts nontrivial visible detectors in the last extraction
round. The risk and count axes have at most16 and4 training-derived quantile
bins, respectively. The stage is part of the state. Training trajectories
estimate the state populations, mean predicted risk \(\bar q_j(s)\), and
transition matrices \(P_j(s'\mid s)\). Empty count subdivisions inherit the
risk-bin mean; empty transition rows use the next-stage training population.

For a joint-head model, define
\[
 M_j=1\{H_j\ne h_0(v_j)\},\qquad
 a_{f,j}(v_j)=P(M_j=1\mid F_j=f,v_j).
\]
The extra head supplies \(a_{1,j}\), while the total failure head supplies
\(q_j\). Their product estimates
\(P(F_j=1,M_j=1\mid v_j)=q_j(v_j)a_{1,j}(v_j)\). Actual \(H_j\) is an
offline training label; inference still uses only visible records and the
baseline estimate \(h_0(v_j)\). The alternative policy state replaces the
defect count by a four-bin version of \(a_{1,j}\). This separates the
predicted total risk from the predicted fraction of failures accompanied by
a wrong baseline hidden pattern.

With `--second-state select`, both state representations are fitted on the
same training trajectories. Validation selects the representation with the
fewest infeasible target risks, then the lowest mean log total cost per accepted
output over feasible targets. This selection occurs before test records are
loaded. A model without the joint head has only the defect-count option.

The state discards information in the full syndrome history. The Bellman
solution is consequently exact for this fitted finite-state Markov model.
Its physical performance is measured separately on independent trajectories.

## Fractional objective and Bellman equation

Let \(A\) indicate acceptance, \(R\) the number of measured rounds, and
\(F_\tau\) the failure label at the stopping endpoint. For each penalty
\(\lambda\), optimize
\[
 \frac{C_0+E[R]+\lambda E[Aq_\tau(v_\tau)]}{P(A)}.
\]
The numerator includes the rounds consumed by discarded preparations. The
main condition has \(C_0=0\). A prospectively specified sensitivity condition
has \(C_0=d=11\) round-equivalents per attempt. This is a hypothetical
preparation overhead, not a measured cultivation cost. It changes the cost
objective without adding quantum gates, fault exposure, sampling, or decoder
calls. Physical rounds \(E[R]\) and \(E[R]/P(A)\) are retained separately
from the total cost \((C_0+E[R])/P(A)\). Both score families and their fixed
comparators use the same \(C_0\). For a trial ratio \(\rho\), backward recursion uses
\[
 J_j(s;\rho)=\min\left\{
 \lambda\bar q_j(s)-\rho,\quad
 0,\quad
 L_{j+1}-L_j+\sum_{s'}P_j(s'\mid s)J_{j+1}(s';\rho)
 \right\}.
\]
The three choices are accept, discard, and remeasure. The final endpoint has
only accept and discard. For initial stage \(i\), bisection solves
\[
 C_0+L_i+\sum_s\mu_i(s)J_i(s;\rho)=0.
\]
Accepting immediately for every state supplies the finite upper bracket
\(C_0+L_i+\lambda\sum_s\mu_i(s)\bar q_i(s)\). Forty-eight bisection iterations
are used. The penalty grid is0 and25 logarithmically spaced values from
\(10^2\) to \(10^7\). Every initial \(L_i\) is considered, including1.

The immediate-only comparison removes the continuation action. A fixed
\(L=d\) comparison additionally fixes the initial endpoint. Both comparisons
retain the same binned state and finite penalty grid. Their difference from
the adaptive policy therefore measures remeasurement within this restricted
policy family. The separate fixed-endpoint evaluation supplies continuous
risk-threshold frontiers, which must also be examined before attributing a
benefit to adaptivity. The adaptive candidate family explicitly includes
every immediate-only candidate, since stopping without remeasurement is an
allowed adaptive strategy. This inclusion was corrected during validation-only
screening, before any adaptive test evaluation. All four score-by-cost families
were then refrozen. The superseded validation-only freezes are retained in
`results/d11_adaptive_pre_fallback_freeze_audit/` for provenance.
Independent validation trajectories select the lowest measured total cost per accepted
output among candidates satisfying the requested risk screen. The final
experiment uses a nominal pointwise95% upper limit for both CNN and virtual
policies. These screens do not claim simultaneous confidence
coverage after selection. The full policy table and selected operating
points are written before any test records are loaded.

The virtual-gap-only ablation uses the same bin counts, objective, schedule,
and selection procedure. Its raw score is minus the virtual gap, followed by
an independently fitted monotone validation calibration. CNN and virtual
policies for both \(C_0=0\) and \(C_0=11\) are frozen before any adaptive
test evaluation. Their paired comparison
reports cost ratios, risk differences, and the difference between their
remeasurement savings. In the memory experiment a shorter window also has
less exposure to physical faults, so a preferred initial length is an
operating point of this experiment rather than a universal round threshold.

## Two-phase trajectory sampling

The physical simulator produces all endpoint labels on each shared noisy
trajectory. Ideal commuting stabilizer/logical snapshots have been checked
against the corresponding standalone memory circuit at every endpoint.
Inference retains every trajectory satisfying
\(B=\bigvee_jF_j=1\), and a simple random sample without replacement of the
\(B=0\) trajectories. Let \(N_0\) be the physical number with \(B=0\) and
\(m_0\) the retained number. The inclusion weights are
\[
 w_i=1\quad(B_i=1),\qquad w_i=N_0/m_0\quad(B_i=0).
\]
Consequently every physical logical-failure event is retained. Policy
acceptance, measurement cost, and remeasurement frequency use the weighted
sample; the accepted-failure numerator is an exact count in the original
physical sample. Selection labels are absent from the online state.

For uncertainty, a paired hierarchical bootstrap draws
\(K^*\sim\operatorname{Binomial}(N,K/N)\), where \(K=\sum_iB_i\), then
resamples \(K^*\) trajectories from the observed \(B=1\) stratum. It
resamples \(m_0\) trajectories from the retained \(B=0\) stratum and assigns
them weight \((N-K^*)/m_0\). The same draw is shared by every endpoint and
policy. Jointly identical outcome vectors are coalesced before multinomial
resampling; this is an exact computational reduction of this bootstrap.

A finite-population correction alone would omit the variation of the
original physical sample. For the all-success composition, the sum of
physical and second-phase variances is
\[
 \frac{\sigma^2}{N_0}
 +\left(1-\frac{m_0}{N_0}\right)\frac{\sigma^2}{m_0}
 =\frac{\sigma^2}{m_0}.
\]
Zero accepted-error outcomes receive an additional nonzero concentration bound
instead of a degenerate bootstrap interval. The final upper bound matches
the fixed-window evaluator: each of three components receives alpha/3,
using a bounded-sum Chernoff upper for accepted failure mass and for P(B),
and a Hoeffding lower for acceptance conditional on B=0. The denominator
keeps only accepted B=0 trajectories. This construction applies to a fixed
policy independently of its unknown physical error rate. Zero-error methods
do not receive a degenerate paired risk-difference or risk-ratio interval;
their individual nonzero risk upper bounds remain available. Bootstrap
intervals and the nominal validation screen are pointwise. Independent-test
outputs also contain simultaneous upper bounds: a Bonferroni allocation
uses alpha=0.05/108 for each of the four score-by-preparation-cost families,
three targets, and nine displayed policy groups. Each policy's three-component
bound then uses alpha/3. A cost ratio is interpreted as improvement under a
shared target constraint only when both policies have simultaneous test upper
bounds below that target. Otherwise it remains a descriptive cost comparison.
Classical inference latency is excluded from the round-count objective; the
specified hypothetical fixed preparation overhead is included through C0.

## Implementation checks

`docs/d11_adaptive_smoke.json` records analytic one-stage and two-stage
fractional-program examples. The inferred optima agree with direct
calculations, including an example where remeasurement is optimal. All
six all-accept policies recover the exact physical endpoint failure counts.
The input-prefix audit changes every future bit, including unused high bits
of a byte straddling the cutoff, and verifies unchanged open input tokens.
Identical policies have identical paired-bootstrap draws.

`tests/test_large_adaptive.py` additionally checks the preparation-cost root:
for state risks0.001 and0.1 with masses0.9 and0.1, one round and penalty100,
the zero-overhead optimum accepts only the first state with objective
1/0.9+0.1. With overhead11, accepting both has objective12+1.09=13.09,
smaller than the first-state-only objective12/0.9+0.1. The code reproduces
both optimal policies and keeps physical round cost separate from total cost.

The implementation is in `src/openwindow/trajectory_selection.py` and
`src/openwindow/large_adaptive.py`. The pure CNN and policy evaluation require
no decoder calls. If the selected model is the virtual-prior residual CNN,
its deterministic input features require one open solve and two fixed-sector
solves per visited endpoint. Scoring all six counterfactual endpoints costs
at most18 online instances per trajectory; including the six existing
offline label solves gives24, below the33-instance budget. These features
contain the baseline's estimated terminal syndrome, never the actual
terminal syndrome. Their cached files retain exact trajectory identities.
