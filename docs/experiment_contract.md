# Experiment and configuration contract

Each YAML file defines one physical circuit and one reproducible point. Paths are relative to
the YAML file. A CLI `--output` override resolves relative to the caller. Saved YAML paths
are absolute. Generated seed streams depend on the physical circuit, master seed, and fixed
chunk partition. Logical columns follow the native Stim observable ordering.

| Section | Configuration |
| --- | --- |
| `name`, `profile` | Required experiment and reproduction profile names |
| `circuit` | `provider`, `code`, `basis`, `distance`, `rounds`, `noise`, `p`, optional native `observables`, `resource` for BB72 or external Stim, optional `visible_rounds` |
| `observation` | `views`, `policy: absent`, optional exclusive `decision_measurements` cutoff and ascending `visible_detectors` subset |
| `decoder` | `checkpoint`, `weights` (EMA by default), `device`, `backend`, `precision`, optional `baselines` and `soft_outputs`. Set `H`, `L`, `seed` for tiny models |
| `execution` | `shots`, `seed`, `chunk_size`, `workers`, `max_inflight`, inference `batch_size`, PyTorch `threads`, `max_buffer_mib` |
| `output` | Required `directory`, `retain_samples` (unified run default false), Zstd `compression` (default 15), `shard_chunks` |
| `analysis` | `acceptance` grid, `thresholds`, and interval `confidence` |

Supported providers are `stim_rotated` with `stim_uniform`, `cascade_surface` with
`surface_legacy`, `cascade_bb72` with `uniform` or `depspam_fm`, and `stim_file` with
`external`. External files require the caller to declare `visible_rounds`. Coordinate-based
surface inference expects the rotated Stim geometry. Released checkpoints use their native
providers. The examples in [configs](../configs) give working values.

## Observations and target

- `closed_reproduction` evaluates all native detections, including the terminal boundary.
- `open_visible_transfer` projects to the selected visible detectors. It requires every raw
  measurement in a detector parity to be available at the cutoff. Legacy CS13 therefore hides
  its entire ideal syndrome round as well as data-readout detectors. The CS13 decision
  follows the native data-idle noise at the end of round 12. That idle adds no records.
  A caller can select fewer
  causally available detector IDs or an earlier cutoff.
- Both views predict the same offline observable labels from one set of Stim samples. The target
  includes the native terminal convention listed in the circuit metadata. There is no additional
  post-decision evolution, reference correction, or label-dependent preprocessing.
- The decoder receives only visible detector columns and static IDs in the open view. It inserts
  token 4 on its original grid at hidden positions and reuses the native pooling and frozen
  weights and BatchNorm statistics. This is an out-of-distribution transfer intervention.

`logical_predictions` and `logical_logits` follow Stim observable order, and positive logits
predict one. The stored `abs_logit` is per observable. `min_abs_logit` is a block ranking
score. One-observable models can emit `sigmoid(-abs(logit))` as a model-implied bit-error
probability. BB72 reliability bins use model-implied probabilities independently per bit,
without multiplying probabilities into a block posterior.

## Matching baselines

`mwpm` uses uncorrelated PyMatching on the complete surface DEM. `mwpm_gap` solves for
(W_0) and (W_1) with the native logical (L_0) parity fixed. It uses the minimum total
log-odds weight over graphlike mechanisms at the specified syndrome. Stim decomposes the
DEM with `approximate_disjoint_errors=True`. The gap model treats the separated components
as independent and combines identical complete parity columns by XOR before projection.
Each candidate mechanism has weight (log((1-p)/p)). The optimizer enforces binary
mechanism choices and the detector/logical parity equations. The signed gap is (W_1-W_0),
and its magnitude ranks blocks. Its associated hard decision is one when the gap is negative.

The `open_naive_mwpm_gap` applies the same graphlike model with detector constraints only
on the visible rows. It retains distinct projected columns with logical action, including
`error(p) L0`. Hidden detector outcomes are unconstrained. The optimization is intended for
bounded surface runs. BB72 surfaces a capability reason when a matching baseline is requested.

The distinction between decision-time observations and destructive diagnostics follows the
boundary discussion in [The Practical Cost of Magic State Cultivation](https://arxiv.org/html/2610.06828v1#A3).
