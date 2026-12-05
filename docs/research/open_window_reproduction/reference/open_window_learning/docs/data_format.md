# Data and information boundaries

## Physical per-window shards

`large_memory` writes NPZ shards of20,000 physical shots. A shard contains
`visible_packed`, `hidden_packed`, `failure`, `observable`, and, for teacher
datasets only, `closed_gap`. Bits are packed little-endian. The metadata
records the exact Stim circuit hash, physical seed, deterministic per-task
seeds, detector partition, failure count, and one ordinary label decode per
shot (two constrained class solves for the small teacher set).

`failure = observable XOR ordinary_closed_MWPM(full_syndrome)`. The main
datasets have no closed gap because it is not needed to train the proper
failure objective. Raw physical shards are regenerable and are omitted from
the distribution archive. Their complete metadata are retained in
`provenance/physical_dataset_manifests.json`.

## Scored two-phase samples

`selection.npz` keeps every physical failure and a simple random sample of
physical successes. Its `weight` is1 for failures and N0/m0 for sampled
successes. Therefore weighted population mass equals the original physical
shot count, while the accepted-failure count retains all observed failure
events. Source global row, shard, and local row identifiers are preserved.
The selection is an offline efficiency technique; the inference worker sees
only `visible_packed`.

`prior.npz` contains deterministic online MWPM features aligned with that
selection. `scores.npz` contains the fixed budgeted Caliper scores and the
same root features. `root_hidden` is the *inferred* terminal sector, represented
as a uint64 for the60 terminal checks ofd=11; it is not `hidden_packed`.
Neither score file includes the actual terminal record.

The compact numeric root format currently supports at most63 hidden checks.
Larger distances require a packed root-bit representation. This restriction
is explicit in the code and does not affect thed=11 experiments.

## Shared adaptive trajectories

The multi-endpoint sampler writes visible history throughL=11, six hypothetical
ideal terminal labels, and audit-only terminal records. Each endpoint's
physical marginal is compared with the corresponding independent circuit's
full correlated DEM. The selected trajectory NPZ retains visible records,
six failure labels, source IDs, and inclusion weights; it omits actual hidden
records. It retains every trajectory failing at any endpoint, plus a random
sample of all-endpoint successes.

At decisionL only the first `nv[L]` visible bits are decoded or embedded.
Future bits sharing the same packed byte are explicitly excluded. Predicted
neural scores and MWPM root features are stored in aligned sidecars. Labels
are used for offline policy fitting/evaluation, never for action selection
on a test trajectory.

## Train/validation/test rules

Training fits model parameters and the empirical transition model. Validation
selects a checkpoint/architecture, fits monotone probability calibration, and
freezes operating thresholds and policy tables. Independent test records are
used for the final numerical comparison. Inference-side selection of actions
does not inspect terminal labels, actual hidden syndromes, or future records.
All postselection rates are per accepted preparation, not per syndrome round.
