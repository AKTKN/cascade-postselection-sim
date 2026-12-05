# Local Cascade open-window implementation

## Source and changes

The implementation is committed on `main` in both Cascade repositories.
Simulator parent `51c58161e1b7637e4861acf63187f8552a0cc8a9` and decoder
parent `33e1c1750fc63562e0b51884f19f1e63f4f7fc40` establish the baseline.
The decoder model port is commit `8d790fe7b57f76ab7aa691fa96aa41bced4de898`. Catalog revision `21c784829d33a489a3ee350652865293ab7d5b14`
served circuits from snapshot `catalog-0.0.1`. Forced-gap reference
`decoder-confidence` was inspected at `92e71aecb8fad3cea5c6d909876a95069e99201f`.
Development and execution ran in the local WSL workspace.

- `catalog_source.py` prepares verified catalog locks, derives the historical
  ideal terminal Z diagnostic, and records strict raw DEM and detector maps.
- `forced_gap.py` checks original mechanism parity and weights for matrix
  root and forced candidates. `surface_gap.py` implements the historical
  three-solve MWPM baseline and the two-solve actual-boundary comparison.
- `open_window.py` handles point preparation and paired scoring through the
  existing CLI. It separates physical and fixed-label shards from score
  shards, allowing scorer changes and interrupted scoring to reuse the data.
- `window_analysis.py` freezes validation thresholds and calibration, applies
  deterministic randomized ties, and reports test error counts, exact
  binomial bounds, calibration, risk curves, and scorer diagnostics.
- `window_training.py` checks split, circuit, inclusion weights and shot IDs
  in the historical cache. It supports atomic optimizer checkpoints and
  deterministic continuation.
- `cascade_decoder/open_window/` contains the three archived model
  architectures, their four supported checkpoint recipes, the input encoder,
  and risk and mismatch training losses.

## Historical d=11 reproduction

Verified ZIP SHA-256
`79ce23d0ae4c92cd0989d8045c47568569c32acd549da2adbaf79714abcc0eae` and all
535 members in the release manifest. Original release revision
`e669a2b38649d42c2a6b348eb90a2dca3f5d3de9`. All six derived d11 circuits,
detector partitions, and strict raw DEMs matched the original construction.
The d3 construction also matched at L1, L2, and L3 and at L1 with p=0.

Re-executed the archived validation freeze, test inference and paired bootstrap
for all four frozen checkpoints and six lengths. Validation had 6M physical
shots and test had 25M physical shots with 150,036 retained test rows. The
original architecture selection again chose Joint. Across 774 matched
performance rows, maximum absolute differences were `3.91e-17` in LER,
`1.04e-14` in acceptance and `4.55e-12` in weighted expected accepted
errors. All four ported CNNs were then run against all 279,568 retained
validation and test rows using the verified archived gap features. The
maximum absolute probability difference was `1.79e-07` across the ports.

Nominal 80% policies frozen on validation, with reproduced figures below.

| L | Physical test shots | Test failures | Joint LER | Caliper LER | Virtual gap LER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,000,000 | 53 | 8.363e-7 | 8.311e-7 | 2.084e-6 |
| 2 | 10,000,000 | 1,459 | 7.731e-6 | 1.113e-5 | 2.030e-5 |
| 4 | 3,000,000 | 2,415 | 4.141e-5 | 5.115e-5 | 8.895e-5 |
| 6 | 3,000,000 | 5,102 | 8.218e-5 | 8.894e-5 | 1.663e-4 |
| 8 | 3,000,000 | 7,999 | 1.295e-4 | 1.150e-4 | 2.250e-4 |
| 11 | 3,000,000 | 13,008 | 2.174e-4 | 1.732e-4 | 3.421e-4 |

At L2, Joint accepted 62 failures at realized acceptance 0.8019892.
Caliper accepted 89 at 0.7993923. The accepted LER ratio was 0.694 with
paired 95% interval [0.538, 0.889]. The archived validation and test evaluation
used its stored Caliper and virtual-gap score arrays. The integrated
candidate check independently recomputed both scores for 384 stratified sample
rows, with three virtual solves and at most 30 Caliper solves per row.

Original Stim source replay used the recorded seed and sampling call for
seven 20,000-shot chunks, including the independent L2 extension. All chunk
failure counts and all 992 retained visible bit strings and failure labels
matched. The recovered full syndromes, observables and actual-closed gap
for those selected rows are in `historical-source-replay/`. A full historical
actual-closed-gap frontier and full fresh regeneration of the historical
train, validation and test populations were outside the bounded runs.

## Fresh paired smoke

Each row used an independently sampled validation split of the same size and
a test split at the same circuit point. In each row every scorer ranks the
same fixed failure flags. Counts in the last three columns are accepted
shots / accepted failures for the nominal 80% validation policy.

| Circuit | Test shots | Test block failures | Closed gap | Virtual gap | Joint CNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Surface d3 L1 | 2,048 | 7 | 1685 / 0 | 1683 / 0 | |
| Surface d3 L2 | 2,048 | 22 | 1662 / 0 | 1647 / 4 | |
| Surface d3 L3 | 2,048 | 28 | 1672 / 6 | 1668 / 8 | |
| Surface d11 L1 | 1,024 | 0 | 820 / 0 | 821 / 0 | 842 / 0 |
| Surface d11 L2 | 1,024 | 0 | 819 / 0 | 834 / 0 | 836 / 0 |
| Surface d11 L4 | 1,024 | 1 | 810 / 0 | 788 / 0 | 808 / 0 |
| Surface d11 L6 | 1,024 | 2 | 764 / 0 | 780 / 0 | 777 / 0 |
| Surface d11 L8 | 1,024 | 4 | 831 / 0 | 825 / 0 | 830 / 1 |
| Surface d11 L11 | 1,024 | 0 | 828 / 0 | 820 / 0 | 821 / 0 |
| Clorco d5 L2, BP-LSD | 64 | 0 | 50 / 0 | 49 / 0 | |
| Gong BB72 L2, BP-OSD | 64 | 0 | 56 / 0 | 54 / 0 | |

Surface used p=.005. Clorco used p=.002 with a native terminal
diagnostic. Gong used p=.003 with its all-detector recipe, native
ideal terminal readout, and all 12 logical observables in order.
On Gong, all 768 virtual forced candidates and 768 closed forced candidates
passed the detector and forced-observable parity checks. The virtual
and closed scorers each spent 832 native solver calls. Fixed labels
used 64 further calls. Clorco had 64 valid virtual and 64 valid closed
forced candidates, with 128 calls per score and 64 calls for labels.

The second d11 L2 run reused the same physical and label shards and added
Caliper, which accepted 802 shots with zero observed failures and made
30,720 online calls. Fresh zero-event bounds remain positive. The fresh
samples are sufficient for integration checks. Their rare-event counts
give limited statistical precision.

BP-LSD and Relay attempts for Gong BB72 L2 were stopped locally after
4m18s and 6m00s before a complete scored validation shard was committed.
BP-OSD completed both 64-shot splits in about 38 seconds each with
peak RSS below 142 MiB. The Relay adapter has a bounded generic profile.
The paper's Relay all-legs compatibility profile remains unverified.
Reference [Wills et al., arXiv v2](https://arxiv.org/html/2605.20346v2).

## Local verification and training

- Simulator suite 33 passed and 1 skipped (existing mocked PBS test).
  Decoder suite 8 passed. Archive suite 37 passed. The simulator baseline before the change was 29 passed
  and 1 skipped. The decoder initial invocation failed two command-line
  subprocess tests because the Conda entry points were absent from PATH.
  With the environment bin directory on PATH and this workspace's decoder
  source selected, all eight passed.
- Both wheels built locally without dependency resolution. Imports verified
  from separate wheel installs while the process was outside both repositories.
- Four archived recipes ran six CPU optimizer updates each on verified
  case-control train data, with a checkpoint at step 3 and continuation to
  step 6. The Joint uninterrupted and resumed weights were bit-identical.
  Validation used fixed weighted draws of 256 records per point. At L2
  the resumed Joint weighted BCE was 0.000875. This was a bounded update
  and resume exercise.
- Historical replay used Stim 1.16.0, PyMatching 2.4.0, Python 3.12.16,
  PyTorch 2.11.0+cpu, NumPy 2.2.6, SciPy 1.16.3, Numba 0.68.1 and
  pandas 3.1.2. LDPC was 2.4.1 and the Relay probe used 0.3.0.
  Archive freeze and test evaluation took 1m42s and 2m01s.
  Peak RSS was 757 MiB and 792 MiB, respectively. The full port
  probability comparison took 3m42s with peak RSS of 865 MiB.
  WSL exposed 20 logical CPUs and 7.7 GiB RAM. The training and inference
  runs used two Torch threads or fewer. CUDA was unavailable.

## Artifacts and local commands

The following paths are relative to the simulator checkout. Generated data,
installed packages and checkpoints are Git-ignored.

| Path | Contents |
| --- | --- |
| `runs/open-window-reproduction/replay/` | Full archived inference, scores, calibration, performance CSV, fixed-policy AUC and plots |
| `runs/open-window-reproduction/archive-integration-check.json` | Integrated circuit and gap scorer parity |
| `runs/open-window-reproduction/all-model-probability-parity.json` | All four migrated CNNs on every retained validation and test row |
| `runs/open-window-reproduction/historical-source-replay/` | Recoverable source-chunk rows and closed-gap audit |
| `runs/open-window-reproduction/fresh-v2/` | Per-point validation, frozen policy, test scores, diagnostics and PDF/PNG curves |
| `runs/open-window-reproduction/datasets/` | Physical shot and fixed-label shards |
| `runs/open-window-reproduction/configs-v2/` | Resolved local run configs |
| `runs/open-window-reproduction/retrain/` | Bounded saved optimizer states and validation receipts |
| `docs/research/open_window_reproduction/FUTURE_QEC_DECODER_SIM.md` | Future adapter contract |
| `runs/open-window-reproduction/*log` | Test, environment, training and execution logs |

From `cascade-postselection-sim`, the following commands use the preserved
local run dependencies and the actual workspace checkouts.

```bash
conda activate cascade_postselection
work="$PWD/runs/open-window-reproduction"
archive="$PWD/resources/legacy/open_window_learning_d11/open_window_learning"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$work/deps:$PWD/src:$PWD/../cascade-decoder/src:$PWD/../qec-benchmark-catalog/src:$archive/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q
(cd ../cascade-decoder && python -m pytest -q)
python scripts/check_open_window_replay.py "$archive" "$work" --rows 64
python scripts/check_open_window_replay.py "$archive" "$work" --all-neural
python scripts/replay_open_window_source_shards.py "$archive" "$work"
python -m cascade_postselection.cli run-window "$work/configs-v2/d11-L02-test.yaml"
python -m cascade_postselection.cli train-window "$work/training-configs/joint32-6.yaml"
```

For a new independent test dataset, change the master seed, `dataset` and
`output` in a copy of the test YAML. Keep the catalog point, decoder,
checkpoint and scorer configuration identical to validation. Final figures
remain **AWAITING_USER_REVIEW**.
