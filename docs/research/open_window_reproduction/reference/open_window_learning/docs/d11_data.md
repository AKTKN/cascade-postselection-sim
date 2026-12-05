# d11 physical sample provenance

All main datasets use ordinary closed PyMatching MWPM labels, one decoder instance per shot, and ideal terminal data readout. Terminal detector records are withheld from online inputs. The p=.005 noise model and initial preparation are identical across window lengths.

| L | Combined training shots | Training failures | Validation failures / 1m | Test shots | Test failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 20,000,000 | 388 | 14 | 3,000,000 | 53 |
| 2 | 10,000,000 | 1,413 | 137 | 10,000,000 | 1,459 |
| 4 | 5,000,000 | 3,941 | 762 | 3,000,000 | 2,415 |
| 6 | 5,000,000 | 8,392 | 1,687 | 3,000,000 | 5,102 |
| 8 | 5,000,000 | 13,554 | 2,646 | 3,000,000 | 7,999 |
| 11 | 5,000,000 | 21,358 | 4,286 | 3,000,000 | 13,008 |

The primary L=2 test was extended by an independent 7m shots before any test confidence-score performance was evaluated. Its final size is 10m; every other L remains at 3m. This precision decision used validation accepted-error rarity. The extra dataset is data/d11_p005_test_extra/L02, with seed 22400007 and the same circuit digest and fixed decoder as the original cohort.

The independent 600k pilot records additionally contain two-class closed gaps and are available only for offline teacher pretraining. They are not reused as validation or test records.

Initial training, extra training, validation, and original test seed bases are 20270001, 20280001, 20290001, and 20300001. For endpoint L, the dataset seed is base+1000003L; NumPy SeedSequence generates 64-bit chunk seeds. The complete audit found 4080 distinct chunk seeds and no duplicates across 31 datasets. Dynamic worker scheduling does not enter seed assignment. The extra primary test uses its specified seed directly, without a per-L offset.

The main train/validation/test totals are 50m/6m/25m shots. Including the pilot gives 81.6m records and 2,504,588,175 compressed bytes. Chunk size is 20,000; main runs use six worker processes, and the primary test extension uses two. Main data use NPZ DEFLATE level1.

For the first 20,000 original test records at each of six L values, resampling from the recorded seed reproduced the detector and observable bits exactly. Re-running the prescribed decoder gave identical predictions and failure labels. Flipping actual hidden records leaves open tokenization unchanged. These checks are recorded in d11_dataset_audit.json.

Independent paired-trajectory datasets are separate from this table. Their endpoint marginal DEMs match the standalone memory circuits. Two-phase selection preserves every endpoint failure and subsamples only trajectories successful at every endpoint; see adaptive_method.md. The trajectory test stays at 3m and is unaffected by the independent L=2 extension.
