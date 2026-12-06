# Local surface-window post-selection experiment

The [rare-event learning study](../../docs/research/rare_learning/README.md) provides the newer frozen estimators, independent evaluation, zero-buffer information bounds and figures.

The [zero-buffer endpoint audit and figures](../../docs/research/surface_buffer0/README.md) evaluate a corrected physical window. The campaign below retains its original terminal-noise model and full-decoder failure label.

The study compares visible-syndrome risk estimators against the complementary gap obtained after an immediate ideal destructive Z readout. It uses a rotated surface Z memory with circuit noise parameter 0.005, distances 11, 13 and 15, and window lengths ceil(d/3), ceil(d/2) and d. All estimators predict failure of the same physical full-syndrome MWPM decoder.

The [campaign report](../../runs/surface-competition-20261205/REPORT.md) contains the measured results. Its directory also holds the selected weights, per-shot data, inference verification and the experiment manifest.

## Apply the frozen estimator

Run these commands in the simulator checkout with the campaign output available. Input is a two-dimensional uint8 NumPy array. Each row holds the visible detector bits from the corresponding prepared point, in the listed detector order, packed little-endian with zero padding. The output score increases with predicted risk. Use the independent calibration table for the chosen operating point.

```bash
source research/surface_window/env.sh
python research/surface_window/predict_visible.py --distance 13 --rounds 7 \
    --input visible.npy --output scores.npy
```

The predictor constructs geometry from the prepared circuit and accepts only visible bits. The normalized post-selection risk curves and frozen-threshold operating points have separate outputs. An experiment-specific model can be inspected by loading the matching CatBoost file or the Joint checkpoint in Python.

## Replay

Use a fresh output directory and the simulator Conda environment. This checkout uses the adjacent decoder and catalog repositories and the simulator's offline reproduction dependencies. CatBoost 1.2.10 was already installed locally in a second Python 3.12 environment. Set `CATBOOST_SITE` to its site-packages path if necessary. The run loads only missing dependencies from that directory after the simulator environment's modules. The manifest records package origins.

```bash
OUT="$PWD/runs/surface-window-replay" bash research/surface_window/reproduce.sh
```

The replay script uses a serial schedule. The original local run processed independent points concurrently. Physical RNG identity depends on the fixed sample call size, Stim version and SIMD implementation. The collection code uses 2,048 shots per sampler call. The archived replay preserves each original shard's call size.

## Reanalysis files

| File in each point directory | Contents |
|---|---|
| `point/point.json` and `point/physical.stim` | Exact circuit identity, model parameters, visible and hidden detector IDs, endpoint measurement cut |
| `{split}.npz` | Physical sample size, all-failure count, seed, local shot IDs, packed full detector rows, native MWPM prediction, true observable, failure and inverse inclusion weights |
| `{split}_features.npz` | Online summary matrix X and packed root hidden estimate, plus separate evaluation-only full class costs, signed closed gap and mismatch labels |
| `{split}_alt.npz`, `{split}_wall.npz` | Visible-only alternative-completion features and geometry of competing virtual matching paths |
| `{split}_cnn.npz`, `{split}_updated.npz`, `{split}_expanded_*.npz` | Saved model scores in the same row order |
| `bootstrap.npz` | Paired bootstrap draws of 80% accepted risk and normalized area, indexed by method |

Use `(d, L, split, ids)` as the physical identity of a retained row. The six tranches are train and augment for fitting, select for choosing the deployable rule, cal for probability calibration and frozen thresholds, and audit and confirm for the locked final population. Summary tables combine tranches using their physical exposures. The archive has a separate population and original shot IDs.
