# Negative sampling for visible-syndrome scoring

The original circuit at each point is sampled under its original noise probability. The archived training tranches retain every decoder failure and a uniform sample of successes. Every experiment below uses these same tranches, physical-shot counts, and failure labels.

## Design

- At distance 11, train one model shared across windows 4, 6, and 11. Within each training tranche, divide successful shots into ten virtual-gap strata. Retain 5%, 20%, or all of the controls and every failure. The uniformly sampled control has the same expected inclusion rate in all ten strata, up to integer rounding.
- For adaptive allocation, a stratum with median virtual gap $g$ receives sampling strength $0.25+0.75e^{-0.35g}/E[e^{-0.35g}]$. Round to fixed quotas with at least one control in every stratum. The exact control inclusion probability $q$ is quota divided by stratum size. Sampling within strata uses seeds 84921 through 84924. Classifier seed, fitting parameters, input features, and held-out data are fixed across methods.
- In the IPW fit, every sampled successful shot receives its archived physical-shot weight divided by $q$. In the alternative likelihood fit, retain the original archived weights and add $-\log q(x)$ to the fitted logit during training for both cases and controls. Because every case is retained, the second-stage sample has positive-to-negative odds multiplied by $1/q(x)$. At inference the model has no sampling offset. Both fits tilt the positive training cost by 100.
- Use only the visible-syndrome wall features and the 24 hypothetical-completion features. Count independently simulated `select` and `cal` shots in the validation metrics. A positive label is a native closed-MWPM failure on the physical shot. The normalized risk–coverage area is integrated over acceptance 70%–95% and divided by unselected LER and by the interval width. Report the separately measured LER at 80% acceptance as well.
- As a secondary all-nine-geometry candidate, average four risk logits with 20% controls and all failures in every training tranche, alternating uniform and adaptive sampling for seeds 84921 through 84924. Use the training likelihood offset for every member. Blend the mean logit with the previous wall_multi estimator using fixed weights 0.70 and 0.30. This choice was fixed before any fresh evaluation was opened, after seeing part of the d=11 development screen. The four averages merge into one CatBoost artifact for inference.
- Training row count measures the final learner's input. The control-selection pilot requires the visible virtual gap upstream. Neither physical draws nor the current cached feature-extraction workload decrease in this retrospective comparison.

## Research basis

Fithian and Hastie proposed using a pilot to preferentially retain conditionally surprising labels, and correcting the resulting sampling bias in logistic regression. Here the gap is a fixed physics-derived pilot. [Local case-control sampling, 2014](https://doi.org/10.1214/14-AOS1220)

Wang, Zhang and Wang compare inverse-probability weighting and a sampled-likelihood log-odds correction for nonuniform negative sampling. Their logistic-model variance guarantees do not establish performance bounds for boosted trees or selective LER. The experiment measures transfer to both. [Nonuniform negative sampling, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a51c896c9cb81ecb5a199d51ac9fc3c5-Abstract.html)

Liu, Wu and Zhou's EasyEnsemble combines classifiers trained on multiple majority-class subsets. The shared minority cases, four subsets and merged scores in the secondary candidate adapt that construction. [Exploratory undersampling, IEEE 2009](https://doi.org/10.1109/TSMCB.2008.2007853)

## Commands

Run from the repository root, with the archived training and validation feature files available.

```bash
source research/surface_window/env.sh
python research/surface_window/rare_controls.py
python research/surface_window/rare_controls_ensemble.py
python research/surface_window/rare_controls_report.py
```
