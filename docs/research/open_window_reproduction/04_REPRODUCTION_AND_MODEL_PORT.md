# Historical reproduction and model port

## 1. Reproduction is the first deliverable

Read the original archive, not just this summary. Its top-level directory is `open_window_learning/`. The archive contains source, selected training/validation/test examples, model checkpoints, saved scores and manifests; it deliberately does not contain all raw physical shards and dense training caches. Do not spend a large local simulation budget recreating material that can already be read from the selected records. Verify the archive's `provenance/release_manifest.json` and `requirements.lock.txt` and record original ZIP SHA-256. Preserve the archive and its output directories read-only; every replay/retrain gets a new output directory. The original historical test set has already been examined during the prior study, so it is a regression/reproduction set, not a new blind test for model-development decisions.

Historical source map:

| Artifact | Use |
|---|---|
| `README.md`, `report_ja.md`, `docs/scientific_formulation.md`, `docs/protocol.md`, `docs/final_review.md` | Authoritative scientific target, execution and previous evaluation |
| `docs/neural_architecture.md`, `docs/large_protocol.md`, `docs/d11_data.md`, `docs/data_format.md` | Architecture and training/selection data contracts |
| `src/openwindow/circuits.py`, `large_memory.py`, `paired_sampling.py`, `exact.py` | Endpoint, physical sampling, fixed label, tiny oracle |
| `bounded.py`, `caliper.py`, `caliper_large.py`, `virtual_prior.py` | Historical surface matching and Caliper; reuse in an isolated compatible scorer |
| `model.py`, `model_large.py`, `hybrid_model.py`, `joint_hybrid_model.py` | Model components and checkpoint loading |
| `large_train.py`, `hybrid_train.py`, `joint_hybrid_train.py` | Training pipelines |
| `casecontrol.py`, `extend_casecontrol.py`, `large_evaluation.py`, `fixed_policy_auc.py`, `latent_analysis.py`, `overlap_audit.py` | Weighted sampling, evaluation, calibration and diagnostics |
| `trajectory_sampling.py`, `trajectory_selection.py`, `large_adaptive.py`, `adaptive_policy.py` | Optional common-trajectory stopping policy reproduction |
| `provenance/physical_dataset_manifests.json`, `evaluation_plan_before_test.json`, `environment.json` | Seeds, physical split identities, pre-registered comparison and old environment |
| `results/d11_tc16`, `d11_tc32`, `d11_hybrid32`, `d11_joint32` | Four frozen `model.pt` checkpoints, `training.json` |
| `results/d11_virtual_train/L*/` | `selection.npz`, `prior.npz`, selection/prior metadata, hidden-mismatch labels; selected train features |
| `results/d11_casecontrol_valid_m30/L*/`, `d11_casecontrol_test_final/L*/` | Final paired weighted records, scores, mismatch sidecars. Do not use historical M32 variants as final comparison. |
| `results/d11_final/` | `selection.json`, `calibration.json`, `architecture_selection.csv`, `performance.csv`, prediction arrays, `fixed_policy_auc.csv`, `fixed_ler_frontier.csv`, `summary.json`, figures |

The previously measured environment is Python 3.12, Stim 1.16.0, PyMatching 2.4.0 and CPU PyTorch 2.15.0 in the archive lock. The current simulator environment selects its own PyTorch 2.11 CPU/CUDA wheel. Treat those versions as distinct receipts; do not assume the archived lock is installable in the current environment or downgrade another project. Start with the existing simulator environment. Check actual versions, dependency availability, checkpoint deserialization and inference parity. If needed, isolate the old code in a separate local venv/Conda environment. Load pickle-based model checkpoints only from the verified user-supplied archive; do not load untrusted weights with `weights_only=False`.

## 2. Historical experiment definition and numerical anchors

Rotated surface Z memory, d=11, physical p=0.005, L={1,2,4,6,8,11}, ideal terminal diagnostic, visible full X/Z history, ordinary closed MWPM label. Exact circuit contract in document 02. The physical label model is created with `circuit.detector_error_model(decompose_errors=True)` and ordinary `pymatching.Matching.from_detector_error_model` in `large_memory.py` (verify remaining arguments and code at runtime); historical class-constrained matching model is separately identified. Strict raw physical sampling in the new platform is compatible only after proving equality of the joint syndrome/observable distribution. Do not substitute a graphified sampler.

| L | Train shots | Train failures | Validation failures / 1M | Test shots | Test failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 20M | 388 | 14 | 3M | 53 |
| 2 | 10M | 1,413 | 137 | 10M | 1,459 |
| 4 | 5M | 3,941 | 762 | 3M | 2,415 |
| 6 | 5M | 8,392 | 1,687 | 3M | 5,102 |
| 8 | 5M | 13,554 | 2,646 | 3M | 7,999 |
| 11 | 5M | 21,358 | 4,286 | 3M | 13,008 |

Historical training totals 50M physical shots and 49,046 failures, 649,046 selected training records (all failures + 100k successes for each L). Validation totals 6M; final test 25M. The 7M additional L2 shots were specified before test-score evaluation. Feature scoring on the final test retains all failures + 20k successes per L, for 150,036 records. The separate 600k closed teacher shots are training-only. Physical chunk size 20,000; seed bases 20270001, 20280001, 20290001, 20300001 with per-L offset 1000003L; extra L2 test seed 22400007. Read exact shard manifests rather than reconstructing seed streams from this description alone.

Expected historical results at nominal validation acceptance 80% (not exact matched realized test acceptance):

| L | Joint CNN LER | Budgeted Caliper LER | Virtual-gap LER | CNN / Caliper |
|---:|---:|---:|---:|---:|
| 1 | 8.363e-7 | 8.311e-7 | 2.084e-6 | two observed accepted failures each |
| 2 | 7.731e-6 | 1.113e-5 | 2.030e-5 | 0.694 [0.538,0.889] |
| 4 | 4.141e-5 | 5.115e-5 | 8.895e-5 | 0.810 [0.653,0.984] |
| 6 | 8.218e-5 | 8.894e-5 | 1.663e-4 | 0.924 [0.809,1.059] |
| 8 | 1.295e-4 | 1.150e-4 | 2.250e-4 | 1.126 [1.010,1.265] |
| 11 | 2.174e-4 | 1.732e-4 | 3.421e-4 | 1.255 [1.145,1.372] |

Primary L2 result: 62 vs 89 accepted failures, acceptance 0.8019892 vs 0.7993923. These are frozen nominal-80% validation policies evaluated on the same weighted test rows. The CNN's advantage is limited to short-window conditions in this comparison, not all L. Historical Caliper is a budgeted independent implementation, not exact original Caliper. A clean reproduction must reproduce this *comparison*, not invent a new closed reference result; archived evaluation did not report the required complete closed-gap frontier across all final rows as its primary comparison. Compute that new baseline with the same F and endpoint when the necessary full detector records can be recovered; record which rows require source replay. Do not impute actual H or closed gap from h0. If selected archived rows lack full truth, replay only needed physical chunks using provenance or run new matched data, and report the distinction.

## 3. Frozen evidence replay before porting

From a verified copy of the extracted archive, follow its README and test commands. For example in an isolated compatible environment (paths relative to archive root):

```bash
python -m pytest -q
python scripts/replot.py
python -m openwindow.large_evaluation \
  --models results/d11_tc16 results/d11_tc32 results/d11_hybrid32 results/d11_joint32 \
  --valid-root results/d11_casecontrol_valid_m30 \
  --test-root results/d11_casecontrol_test_final \
  --output /absolute/new/path/replay --threads 2 --freeze-only
python -m openwindow.large_evaluation \
  --models results/d11_tc16 results/d11_tc32 results/d11_hybrid32 results/d11_joint32 \
  --valid-root results/d11_casecontrol_valid_m30 \
  --test-root results/d11_casecontrol_test_final \
  --output /absolute/new/path/replay --threads 2 --resume
```

Do not overwrite archived files when running a script such as `replot.py` that may write into `results/`; execute in a scratch copy or direct outputs to a separate location. Run the original implementation first; compare the frozen policy and archived inference arrays separately from recomputing validation calibration. Use archive version as golden reference. Recompute accepted numerator and denominator independently from saved rows, not just copy summary CSV. For each L verify physical and selected populations, source ID, ordered row IDs, weights, F, h0, gaps, checkpoint identity, scalar scaling, and selection. Replay at least two nonoverlapping source chunks and check V/H/O/ordinary closed prediction/label against any retained source rows and manifest. Stim deterministic replay is version/platform and chunk-sensitive; exact historical archive equality is a strong test, while independent distribution agreement is a different claim. A changed version or algorithm must receive its own identity.

Port acceptance: compare archive vs new code on the same selected data, all six L, all four checkpoints and historical virtual/Caliper score caches. Compare logits/risks, ordering, accepted counts, weighted risk, calibration and AUC. First verify exact input tensors and state_dict parameters; then require FP32 inference agreement within a justified tolerance (suggest atol=1e-5, rtol=1e-5 for logits, tighter if achievable) and quantify any rank/tie-policy differences. CPU exact parity is the first criterion; GPU precision is a separate experiment. If frozen threshold decisions differ due to near-ties, diagnose and report, do not loosen acceptance until it passes. Re-evaluation should reproduce primary historical counts/ratio when using archived scores/policies. If recomputation differs, identify changed rows and cause. Cache replay alone is not an end-to-end fresh implementation test; follow with actual new catalog circuit, sample and score smoke runs.

## 4. Model and training specification

Port exactly before changing it. Preserve native checkpoint architecture/config, hidden coordinate order, token encoding and parameter names or provide a deterministic tested conversion with original hash. Use the archived model source rather than reconstructing a diagram. New model adapters may accept a standard prepared observation and translate to historical tokens. Hidden truth must not reach `forward` or its preprocessing, including train input features.

### Pure CNN

`TimeChannelCNN` takes right-aligned visible temporal token history with 2*max_L+4 input planes (signed detector values, observation masks for each age, static check type and terminal location masks). Projection by 1x1 convolution, six spatial bottlenecks with GroupNorm and SiLU, check-to-data convolution, logical support and global pooling, MLP risk head. Archived d11 max_L=11; exact layout and scalar normalization in source. Do not change time alignment or substitute original Cascade's missing-token representation. Width 16/32. A separate closed-gap teacher was used for initialization only; final failure-label BCE. Reproduce architecture and checkpoint inference; full pure-model retraining requires regenerated raw train/teacher data, so mark it optional under compute budget rather than silently change its training recipe.

### Residual CNN

With virtual gap G and root h0, baseline logit fitted on training data per condition, then

\[
g_\theta=b_L-a_LG+r_\theta(V,h_0,G,w_0,L,p),\qquad q_\theta=\sigma(g_\theta).
\]

Initialize residual output at zero; archived input context includes logit(p), L/d, G/10, w0/50, mean(h0) and the ordered h0 bits, plus hidden plane. Confirm exact transformations and prior buffers from source. Use packed boolean vectors in new generic transport; keep legacy uint64 compatibility in the adapter only. Its `online_context` supports at most 63 hidden bits; do not use it for BB or larger distances without a separate validated generalized representation. The h0 plane uses geometry mapping of terminal checks, not arbitrary detector index reshape.

### Joint residual CNN

Let M=1[H != h0(V)]. Learn q=P(F=1|V), u0=P(M=1|F=0,V), u1=P(M=1|F=1,V). The head represents four joint probabilities with a shared representation. At inference derive b=(1-q)u0+qu1, q_out=q*u1, and q_in=q*(1-u1)/(1-b) when b<1; q-q_in=Cov(F,M|V)/(1-b). Actual M and F only used as training/evaluator labels. Never claim head estimates full H posterior.

Under balanced case-control extraction within each L/p/target stratum, let pi=P(F=1) from physical *training* population. A physical-risk logit g is trained by

\[
\mathcal L=\operatorname{BCEWithLogits}(g-\operatorname{logit}\pi,F)+0.1\operatorname{BCEWithLogits}(a_F,M)+10^{-5}E[r^2].
\]

Here a_F is the auxiliary logit indexed by observed F, not predicted F; do not apply prior offset to auxiliary conditional. Inference is sigmoid(g), not sigmoid(g+logit pi). If sampling ratio changes, correct for the actual class inclusion odds; if pi=0 or 1 in a bounded dataset, mark prior unidentifiable and do not use infinities as finite training offsets. Stratify by condition and target identity. Use physical weights for validation, not balanced loss as an evaluation risk. Record actual sampling/optimizer/checkpoint config. Joint archive used width 32, blocks 6, 4500 steps, batch512, lr 0.001, AdamW weight_decay 1e-4, beta=0.1, residual penalty 1e-5, eval every750, seed85841027, selected step1500. Inspect saved `training.json` for all options.

| Historical model | Parameters | Selected step | Final common validation normalized AUC |
|---|---:|---:|---:|
| TimeChannelCNN-16 | 4578 | 2500 | .37873 |
| TimeChannelCNN-32 | 16514 | 1000 | .37136 |
| VirtualResidualCNN | 16738 | 2250 | .07071 |
| JointVirtualResidualCNN | 19044 | 1500 | .06537 |

The original pure and residual checkpoints were trained/selected using their own criteria (e.g. normalized BCE); final cross-architecture selection used common normalized AUC over nominal acceptance 0.70-0.95 and six conditions. Do not misstate the 7.6% difference between residual and joint as controlled causal ablation of the auxiliary head. The reproduction first imports frozen checkpoints and data. Then validate one train/update/resume for each implemented recipe, and run at least a bounded joint retraining on archived selected training features using the historical recipe if resource preflight permits. Full-scale from-scratch training requires explicit resource assessment; run available joint recipe before generating fresh physical shots if its inputs are complete. Record any changed environment/sampling/optimizer and distinguish training replication from frozen inference replication.

## 5. Optional adaptive replay

Not a prerequisite for static platform, but retain the interface for future adaptive state selection. Historical common trajectories contain multiple true endpoint labels. Use selected common records, not independent endpoint shots masquerading as a trajectory. Learn 16 risk bins x4 auxiliary bins transition matrix, optimize accept/discard/remeasure on train/valid, test at chosen true endpoint only. Replay `scripts/run_d11_adaptive.py --threads-per-inference 2 --bootstrap 500` in scratch copy if resources permit, and compare archived policy outputs. C0=0, target1e-5: 93.649% accept, LER2.848e-6, upper9.470e-6, no remeasurement. C0=11 (hypothetical prep cost), target3e-5: .977% remeasure, 99.820% acceptance, 1.0221 mean rounds, certified LER1.469e-5 (upper2.632e-5), cost reduction .617%. This is finite-state fitted model behavior, not optimal belief-state control or a demonstrated cultivation benefit. Only undertake new trajectory simulation after static gates pass; do not introduce RL now.
