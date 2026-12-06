# Conditional labels for rare window failures

The experiment fixes the corrected $d=11$, $L=4$ window and predicts failure of the open MWPM logical estimate $a(V)$. Ninety independent terminal gate locations supply an exactly enumerable joint distribution of their visible contribution $S$ and observable flip $T$. All other physical channels form a disjoint circuit with contributions $V_B,O_B$. For each training sample, combine $V=V_B\oplus S$ and compute the open decision from $V$.

The hard target is $Y=a(V)\oplus O_B\oplus T$. For the conditional target, look up $p_S=\Pr(T=1\mid S)$ in the physical channel table. Set $Q=p_S$ when $a(V)=O_B$, and $Q=1-p_S$ otherwise. This integrates over every strip fault compatible with the sampled strip signature. The same draw supplies both training targets. The hard label has exactly the law of the open failure in the full physical circuit. The conditional target satisfies $E[Q\mid V]=E[Y\mid V]$ by iterated expectation. Cross-entropy is linear in its target, so the population training objective is preserved. This is a partial conditional expectation of a random training label. The remaining bulk fault realization also varies among samples. The construction is related to using class-probability targets to reduce objective variance. [Menon et al., ICML 2021](https://proceedings.mlr.press/v139/menon21a.html)

## Comparison

Three independent training seeds each generate 32,768 windows. The 4,096- and 16,384-window fits use nested prefixes of those same draws. The CatBoost depth, iterations, learning rate, regularization and model seed are fixed across all arms. Both feature sets use only total visible detector bits at inference. The original set contains 14 entries from the open correction weight and perturbed logical-sector solves. The expanded set adds the 16 measured boundary bits, six nearby detector counts, and one lookup of $p_s$ evaluated at the **total recorded boundary bits**. The training-only $S$ and $O_B$ are available only when forming the conditional target.

The evaluation sampler draws 131,072 new shots directly from the full corrected Stim circuit. Every fitted model is evaluated on those same shots. Each entry reports the arithmetic mean over three independently trained models. The 95% paired intervals resample the evaluation shots with shared Poisson bootstrap weights, recomputing thresholds at fixed coverage. They quantify held-out sampling variation conditional on these three training realizations.

| Physical training shots | Features | Hard-label LER | Conditional-label LER | Hard-label nAURC | Conditional-label nAURC |
|---:|---|---:|---:|---:|---:|
| 4,096 | Open gap and costs | 0.04440 | 0.04269 | 0.44844 | 0.44128 |
| 4,096 | With visible strip features | 0.03800 | 0.03630 | 0.39494 | 0.38223 |
| 16,384 | Open gap and costs | 0.04076 | 0.04017 | 0.43149 | 0.42747 |
| 16,384 | With visible strip features | 0.03467 | 0.03426 | 0.37168 | 0.36719 |
| 32,768 | Open gap and costs | 0.03987 | 0.03993 | 0.42727 | 0.42571 |
| 32,768 | With visible strip features | 0.03369 | 0.03354 | 0.36513 | 0.36162 |

At 32,768 examples with strip features, the mean area difference was −0.003508 (paired 95% interval −0.004070 to −0.002649). The LER difference at 80% coverage was −0.000149 (−0.000333 to +0.000091). At 4,096 examples the conditional target gave larger observed reductions on both metrics. Generating more independent windows still improved performance with both targets. The full-budget mean LER 0.03354 is much higher than the certified lower bound 0.00062246 for this case.

Averaged over the three full training cohorts, the hard-label mean was 0.133067 and the conditional-label mean was 0.132865. The paired differences in units of the independently sampled strip-label standard error were 0.47, 0.6, -0.37. The variance decomposition estimated that conditional labeling removed 21.3% of individual-label variance. The independent direct test produced 17,253 failures among 131,072 physical shots (0.131630). The variance fraction describes labels; the measured risk–coverage curves quantify training performance. [Seed-level metrics](learning_points.csv) · [Label diagnostics](learning_targets.csv) · [Paired intervals and execution receipt](learning_receipt.json)

Run `python research/surface_window/window_ambiguity_learning.py` after sourcing `research/surface_window/env.sh`. One CPU completed the three-seed study in 165 seconds with peak process memory of 444 MiB. The full-budget checkpoint identifiers are recorded for replay. [Model hashes](learning_model_hashes.json)
