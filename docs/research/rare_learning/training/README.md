# Importance-weighted training of the visible-syndrome ranker

These experiments use the original rotated surface-code Z-memory circuit at physical noise 0.005, zero buffer, and ideal destructive readout. Each label is an error of the native full-syndrome MWPM prediction against the sampled observable. The endpoint noise of the original campaign is retained. Results apply to this circuit and label. The deployed CatBoost ranker sees only features computed from visible checks.

## Fixed-shot training at distance 11, window length 4

Each model trained on 180,000 independently simulated shots and used the same 260-tree learner and visible features. Three independent training seeds per method were evaluated on the same two million newly generated physical circuit shots, with 1,590 closed-decoder failures. Mean metrics below average the evaluations of the three individual models. The normalized risk–coverage area averages conditional LER from 70% to 95% acceptance and divides by the unconditional LER. Smaller values denote better rankings.

| Training distribution | Failures per training run, mean | Failure-weight ESS, mean | Normalized area | LER at 80% acceptance | Generation and feature time |
|---|---:|---:|---:|---:|---:|
| Original circuit | 152 | 152 | 0.07587 | 4.458 × 10⁻⁵ | 25.2 s |
| Fixed strip mixture | 5,161 | 217 | 0.07009 | 4.063 × 10⁻⁵ | 57.9 s |
| Pilot-adapted strip mixture | 1,832 | 307 | 0.06942 | 3.979 × 10⁻⁵ | 44.0 s |
| Original circuit, 1.2 million training shots | 926 | 926 | 0.06635 | 3.729 × 10⁻⁵ | 48.8 s |

Compared with 180,000 uniform shots, adaptive training reduced normalized area by 8.5% and LER at 80% acceptance by 10.7%. Conditional on the six fitted models, paired bootstrap 95% intervals for the adaptive-minus-uniform differences were [−0.01023, −0.00284] and [−1.01 × 10⁻⁵, −0.064 × 10⁻⁵], respectively. For fixed strips, the area interval was [−0.00959, −0.00222] and the LER interval was [−0.908 × 10⁻⁵, +0.084 × 10⁻⁵]. These intervals reflect evaluation-shot uncertainty. Three training seeds provide limited information about between-training variation. The greater number of uniform shots attainable in similar workstation time matters for resource allocation. Timing covers simulation, oracle labeling, retention, and online feature generation. It excludes CatBoost fitting and bootstrap evaluation. Concurrent local research jobs introduce wall-clock variation.

## Adding 540,000 training shots to the existing 1.42 million

The existing 1.42 million uniform training shots had 1,083 failure cases and 19,000 retained controls. Each supplement pooled three 180,000-shot training tranches. All four variants used the same 440-tree geometry-specific model and the same matching-wall features.

| Supplement | Normalized area | LER at 80% | Accepted failures |
|---|---:|---:|---:|
| Existing 1.42 million alone | 0.06418 | 3.313 × 10⁻⁵ | 53 |
| Original circuit | 0.06292 | 3.438 × 10⁻⁵ | 55 |
| Fixed strip mixture | 0.06075 | 3.438 × 10⁻⁵ | 55 |
| Adaptive strip mixture | 0.06265 | 3.750 × 10⁻⁵ | 60 |

With the larger existing training set, both strip variants' paired test intervals for their advantage over the equally sized uniform supplement include zero at both operating metrics. The 180,000-shot learning gains do not establish an improvement for the existing full-data model. The [per-seed uniform and fixed-strip results](d11_L4.json), [adaptive results](d11_L4_adaptive.json), [cost comparison](d11_L4_cost.json), and [supplement comparison](d11_L4_augment.json) retain counts and individual estimates.

## Transfer to distance 15, window length 5

The training algorithm, proposal grid, sample budgets and model hyperparameters were fixed before scoring a different set of two million original-circuit shots. It contained 482 failures. All training and evaluation seeds differ from the distance-11 experiment.

| Training distribution | Raw failures, mean | Failure-weight ESS, mean | Normalized area | LER at 80% | Generation and feature time |
|---|---:|---:|---:|---:|---:|
| Uniform, 180,000 shots | 48.7 | 48.7 | 0.04796 | 7.917 × 10⁻⁶ | 64.1 s |
| Adaptive, 180,000 shots | 1,799 | 41.8 | 0.03860 | 7.083 × 10⁻⁶ | 115.4 s |
| Uniform, two 180,000-shot tranches combined | 97.3 | 97.3 | 0.05027 | 9.167 × 10⁻⁶ | 128.2 s |

At equal shots the 19.5% normalized-area decrease had a paired test-only 95% difference interval of [−0.01511, −0.00416]. The LER difference interval was [−2.22 × 10⁻⁶, +0.42 × 10⁻⁶]. Each single model had 9–18 accepted failures, below the campaign's 20-event comparison threshold at 80% acceptance. The individual runs had fewer effective weighted failures with the adaptive proposal even as ranking area improved. Failure-weight ESS measures the variance of a failure-mass estimate and ranking area measures prediction utility across syndromes.

For the time comparison the three uniform pairs share training tranches and use the sum of their measured generation costs. They retain roughly twice the controls of a single adaptive run. The point estimates describe this specific reuse of existing data. The three-model deployable ensemble had area 0.04053 for uniform training and 0.03412 for adaptive training, with 10 accepted failures and LER 6.25 × 10⁻⁶ in each ensemble. [Transfer results](d15_L5_adaptive.json) · [Uniform paired-tranche timing](d15_L5_cost.json)

An exploratory supplement reused the original 3.42 million distance-15 training shots, which contained 814 failure cases and 19,000 retained controls. The original-only fit had normalized area 0.03663 and 12 accepted failures. Adding 540,000 uniform shots produced 0.03704 and 11 accepted failures. Adding 540,000 adaptive shots produced 0.03873 and 11 accepted failures. The adaptive-minus-uniform area interval [−0.00148, +0.00627] includes zero. The attempted transfer supports a fixed-shot advantage on small training sets for the integrated ranking metric; the two larger-data supplements provide no evidence of a gain over the equally sized uniform supplement. [Supplement results](d15_L5_augment.json)

## Sampling and inference

The target distribution is the original circuit's exact, undecomposed Stim detector error model, including the observable channel. Its raw DEM SHA-256 at this point is `2b5886d7b969020a4b48f0a4908c60820e914f9c444c3133c2b5ce4975f7020f`. The uniform arm and evaluation both sample the physical circuit directly.

Proposal components multiply the activation odds of selected raw Bernoulli mechanisms by a constant. One component leaves all odds unchanged. A second tilts all measured-basis mechanisms moving along the logical direction, including boundary edges. Four more components restrict this change to overlapping transverse strips. For a component with multiplier $s$, mask $J$, and active raw fault vector $e$, $Q_s(e)/P(e)=s^{\sum_{j\in J}e_j}/\prod_{j\in J}[1+(s-1)p_j]$. Exact stratified draws from the components use the full mixture likelihood $P(e)/\sum_k a_k Q_k(e)$, where $a_k$ is the fraction assigned to component $k$. One mixture component always draws from the target, bounding the largest importance weight.

The adaptive method keeps its first 30,000 pilot shots in the training budget and minimizes the estimated second moment of the importance-weighted failure indicator over a fixed proposal grid. The remaining 150,000 shots use the pilot's selected mixture. Each stage retains its own sampling density for the weight. Per-stage unbiased integration survives adaptation because the second proposal depends only on the earlier pilot. CatBoost minimizes a class-weighted empirical objective, retaining every failure and using Bernoulli-sampled controls corrected for their inclusion probability. A factor of 100 on the failure term is the same in every arm. The final output is an uncalibrated ranking score.

Nonuniform retention and rare-event information in logistic learning motivate measuring failure-case information and predictive risk together. The bounded mixture follows defensive importance sampling, and the pilot objective follows variance optimization for importance sampling. This application uses raw-DEM strip odds and CatBoost. [Wang et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/a51c896c9cb81ecb5a199d51ac9fc3c5-Abstract.html) · [Hesterberg, Technometrics 1995](https://doi.org/10.1080/00401706.1995.10484303) · [Ryu and Boyd, Adaptive Importance Sampling](https://web.stanford.edu/~boyd/papers/adaMC.html)

## Reproduction

Run from the simulator checkout with the original campaign points prepared. Development used Python 3.12.16, Stim 1.16.0, PyMatching 2.4.0, CatBoost 1.2.10, NumPy 2.2.6 and SciPy 1.16.3. Packed circuit truth passes only through simulation, labels and validation. The importance-weight check enumerates all 16 latent states of a toy model and reconstructs all detector/observable bits for 256 records from four physical proposal components.

```bash
source research/surface_window/env.sh
python research/surface_window/rare_training_checks.py
python research/surface_window/rare_training.py train
python research/surface_window/rare_training.py test
python research/surface_window/rare_training.py evaluate
python research/surface_window/rare_training_adaptive.py
python research/surface_window/rare_training_cost.py
python research/surface_window/rare_training_augment.py
python research/surface_window/rare_training_inference.py
python research/surface_window/rare_training_adaptive.py --d 15 --L 5
python research/surface_window/rare_training_cost.py --d15
python research/surface_window/rare_training_augment.py --d 15 --L 5
python research/surface_window/rare_training_inference.py --d 15 --L 5
```

`AdaptiveWallRanker(d,L)(packed_visible)` scores a batch of little-endian visible checks in the prepared detector order. For previously computed feature arrays, `ranker.scores(features)` reads only the leading matching-wall columns and averages the three geometry-specific raw logits. At distance 11, the three-seed ensemble produced area 0.06712 and LER 3.938 × 10⁻⁵ with adaptive training. The equally pooled uniform ensemble produced 0.07046 and 3.875 × 10⁻⁵. The per-seed means in the first table measure the expected performance of one 180,000-shot fit. Checkpoints and shot-derived features reside under `runs/surface-rare-training/`.
