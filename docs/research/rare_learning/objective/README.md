# Learning to rank rare decoding failures

Across nine surface-code windows, changing the training objective gave a small improvement in the selection score at the full training budget. Its paired 95% interval includes zero. At half the training budget the original supervised learner had lower normalized risk–coverage area on both validation sets. This trial gives no evidence that optimizing the ranking loss can halve the required number of physical shots.

## How the loss uses a failure

For a fixed decoder and target coverage, the optimal selection rule orders inputs by their conditional expected loss. Here the loss is the indicator that closed MWPM predicts the wrong observable; the online input consists of visible checks. Franc, Prusa and Voracek learn an uncertainty score to preserve that ordering. Partial-AUC objectives likewise allow training to concentrate on the operating region, as shown by Zhu and colleagues. [Franc et al., JMLR 2023](https://jmlr.org/papers/v24/21-0048.html) · [Zhu et al., ICML 2022](https://proceedings.mlr.press/v162/zhu22g.html)

We adapted LambdaRank to post-selection. At each boosting stage we estimated each row's rank using the case-control weights within its geometry. For a failure at physical rank fraction $u$, its contribution to the normalized risk–coverage area is proportional to $h(u)=\sum_j b_j\mathbf{1}[u\leq a_j]/a_j$. The six coverage levels $a_j$ are 70% to 95% at 5-point intervals, with trapezoidal weights $b=(0.1,0.2,0.2,0.2,0.2,0.1)$. Ties use fractional acceptance. Each failure–success pair gets multiplier $|h(u_i)-h(u_j)|+0.03$ on its logistic ranking gradient. The constant preserves a global ranking gradient for pairs in the same interval. We group opposite-class scores in bins of width 1/12 to calculate pair derivatives in bounded memory. A tied-rank fixture reproduced the benchmark's normalized area to floating-point precision. [Burges, Ragno and Le, NeurIPS 2006](https://papers.neurips.cc/paper_files/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html)

The first half of each training tranche fits the initial CatBoost failure classifier. Scores on the disjoint second half provide starting ranks for eight regression updates. The symmetric trial repeats this with the halves reversed and averages the resulting scores. A split-matched cross-entropy continuation controls for the extra fitting stages. A fully supervised learner trained on both halves at once provides the ordinary reference. All models use the same visible wall and 24 sampled-completion features. The reported blended scores combine 70% of that learner with 30% of the pre-existing wall/CNN estimator. Physical shot counts refer to the new learner and exclude pretraining of this common component. The standalone results are also recorded.

## Validation

Each geometry contributes equal weight. Selection has 100,000 independently simulated physical shots per geometry, calibration has 80,000. LER below is conditional on retaining 80%. The nine geometries have training totals of 7,265,000 or 14,530,000 physical shots, containing 7,720 or 15,269 decoding failures. This training objective reuses those samples.

| Physical training shots | Learner | Selection nAURC | Selection LER | Calibration nAURC | Calibration LER |
|---:|---|---:|---:|---:|---:|
| 7,265,000 | Ordinary supervised | 0.038056 | 5.00e-5 | 0.048089 | 4.34e-5 |
| 7,265,000 | Split cross-entropy | 0.039165 | 4.86e-5 | 0.048558 | 4.51e-5 |
| 7,265,000 | LambdaRank | 0.038971 | 4.72e-5 | 0.049144 | 4.17e-5 |
| 14,530,000 | Ordinary supervised | 0.036979 | 4.58e-5 | 0.049141 | 4.17e-5 |
| 14,530,000 | Split cross-entropy | 0.039937 | 5.00e-5 | 0.047394 | 4.34e-5 |
| 14,530,000 | LambdaRank | **0.036769** | 4.86e-5 | 0.048504 | 4.17e-5 |
| 14,530,000 | Symmetric LambdaRank | 0.037961 | 4.72e-5 | 0.048929 | 3.99e-5 |
| 14,530,000 | Average of two half-data classifiers | 0.037577 | 4.86e-5 | 0.047730 | 4.17e-5 |

For the full-budget LambdaRank candidate, the difference from ordinary supervised learning in selection nAURC was −0.000210 (paired 95% interval −0.002982 to +0.002138). The selection LER difference was +2.78e-6 (−7.07e-6 to +7.96e-6). We used 1,000 paired resamples per geometry with a shared resample across methods, recomputing physical rank thresholds in each replicate. These intervals describe test-sampling variability for the fitted models; additional independent training seeds would be needed for training variability. [Per-window measurements](point_metrics.csv) · [Paired differences](paired_differences.csv)

## Reproduction

Run from the simulator checkout with the prepared competition tranches, feature caches and nested pilot models from `sample_scaling.py`.

```bash
source research/surface_window/env.sh
python research/surface_window/rare_objective.py
python research/surface_window/rare_objective_crossfit.py
python research/surface_window/rare_objective_compare.py
```

The single-direction candidate loads its pilot and residual stages with `rare_objective.load_continuation()`. Pass the wall-plus-completion feature matrix and the previous visible estimator's raw score to `make_candidate(pilot, stages, features, baseline)`. The output ranks failure risk, with larger values indicating higher risk. Peak process memory in the two training runs was 559 MiB and 471 MiB. [Checkpoint identities](model_hashes.json)
