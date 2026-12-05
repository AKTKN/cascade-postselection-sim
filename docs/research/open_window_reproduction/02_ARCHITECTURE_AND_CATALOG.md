# Architecture, circuit supply and integration boundaries

## 1. Package responsibilities

The existing simulator is the experimental workspace. Extend its configuration, circuit preparation, sampling, execution, storage, analysis and training orchestration. Keep the published Cascade checkpoint path and its existing `native_observable` experiment unchanged. The sibling `cascade-decoder` owns neural network architecture, tensorization and checkpoint/training primitives. Add new model classes under an independent namespace so existing Cascade checkpoints are not invalidated. The previous JointVirtualResidualCNN is Cascade-inspired, not a checkpoint of the original Cascade network; reproduce it as its own model first.

`qec-benchmark-catalog` supplies physical circuit recipes and source metadata. Do not implement new per-family circuit generators in the simulator. `decoder-confidence` is the authoritative reference for the owner's forced-gap implementations, not a second experiment runner. Reuse appropriate pure algorithmic code through a narrow adapter or a small documented extraction of the relevant functionality; preserve license/attribution and reference commit. Do not make the new simulator depend on that repository's Parquet paths, Hydra configs or analysis internals. `qec-decoder-sim` is the intended future home for general post-selection analysis, but is read-only in this milestone. Avoid building a second independent generic DEM manager or benchmark framework if its interfaces can be reused without coupling the project to private internals. Use its public data contracts as the design reference, not an excuse to migrate the entire current simulator now.

## 2. Catalog source contract (mandatory for new physical experiments)

Use the installed catalog public API, not direct imports of vendored generators. Inspect the local installed package and `docs/api.md`/`docs/presets.md` before coding; the checked reference is catalog commit 21c784829d33a489a3ee350652865293ab7d5b14. Example of the actual public API:

```python
import qec_benchmark_catalog as qbc

cat = qbc.Catalog.open()
info = cat.describe("surface/rotated/stim-uniform")
request = cat.resolve(info.id, distance=11, rounds=2, p=0.005, basis="Z")
bundle = cat.materialize(request)
assert isinstance(bundle, qbc.CircuitBundle)
checks = cat.validate(bundle, strict_dem=True)
lock = bundle.export(prepared_dir)
source = qbc.Catalog.open(offline=True).load_lock(lock)
```

The `basis` argument in the example must be checked against the local recipe schema; `describe().parameter_schema` and the resolved defaults are authoritative. Validate check records and do not proceed on failed integrity/structure validation. Resolve once per physical condition; prepare network inputs before workers start. Record snapshot ID/hash, recipe ID, requested and resolved parameters, provider version/source revision, upstream artifact checksums, circuit digest, metadata, catalog lock, Stim version, raw DEM options and digest, and any consumer transformation. Persist the original catalog export unmodified. Do not mutate the catalog CircuitBundle and then export it as an original artifact. A DemBundle is not a physical circuit and cannot be used to infer record availability; reject it for endpoint/visibility experiments unless a separately validated physical circuit and provenance exist.

Planned schema (adapt names to the existing typed config instead of creating redundant parallel config loaders):

```yaml
circuit:
  provider: catalog
  recipe: surface/rotated/stim-uniform
  parameters: {distance: 11, rounds: 2, p: 0.005, basis: Z}
  terminal_protocol: ideal_terminal_z_diagnostic_v1
observation:
  mode: endpoint_sweep
  sector: xyz
  cutoff: before_terminal_diagnostic
  views: [open, closed]
target:
  kind: closed_decoder_failure
  decoder: pymatching
  failure_policy: explicit_error_on_invalid
```

This is a proposed extension, not a currently accepted YAML. Preserve the current simulator's smoke/reproduction configs and schema compatibility. `basis`, `code`, recipe availability and round units must be validated from `Catalog.describe`, not guessed from code distance. Prefer `catalog.export` + `load_lock` for local replay, shared resources and eventual offline deployment. Do not fetch every catalog source unnecessarily.

## 3. Exact historical endpoint reconstruction

The original archive's `src/openwindow/circuits.py:make_memory` constructs `stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=L, after_clifford_depolarization=p, before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p).flattened()` and removes exactly one `X_ERROR` immediately before the final data `M`, with identical targets, when p>0. Everything else is retained. The final Z measurement is ideal and no additional fault is inserted between last extraction and it. The historical hidden IDs are the final `t=L` detectors, `nh=(d^2-1)/2`; they are contiguous at the end. d=11 gives 60 hidden bits. Do not assume this simple coordinate/order property for other families.

For reference reproduction, use the catalog Stim-uniform recipe for the *base* circuit. Implement a named, versioned consumer-side `ideal_terminal_z_diagnostic_v1` transform that exactly reproduces the historical removal and checks operation count, location and targets. Retain an original catalog lock plus derived circuit and transform receipt. Test equivalence of the derived circuit with the historical generator (flattened instruction equality and digest where representation permits, detector/observable order, detector coordinates, measurement dependencies, DEM channel equality, all p and L in the historical campaign). The old generator is a golden validation oracle, not a production provider. Check p=0 behavior. If the catalog base differs, explain the exact diff; never silently substitute a different circuit, convention or schedule. Keep a legacy replay path identified by the original artifact only, and either prove compatibility or fix the named transform/recipe in the future. A new circuit must not be labelled a reproduction until equivalence passes.

Do not impose the Stim-specific transform on other sources. Some catalog circuits (e.g. Gong BB generator) already use ideal final readout; some color circuits have source-specific final basis or boundary scheduling. For each source, inspect the actual circuit, detector dependencies and catalog metadata. Record explicit `native_terminal` versus `ideal_terminal_diagnostic` semantics and use only validated transformations. If a compatible terminal protocol is absent, use native endpoint with a distinct target and document it; do not erase arbitrary premeasurement noise. Derive visible IDs causally from record dependencies and cutoff, retaining a tested full-to-view map. In an endpoint sweep, cut immediately before the designated destructive diagnostic, not necessarily before all final ideal ancilla measurements. A detector with any unavailable dependency is hidden; the actual logical outcome remains evaluator-only regardless of its dependencies. For color schedules with time-dependent data roles, do not infer data qubits from a single static mask. Verify explicit detector basis metadata and preserve native coordinate annotations for Chromobius. A static Cascade checkpoint must have matching geometry, order, basis and expected temporal shape; fail preflight rather than reshaping/padding into a different code.

## 4. Reusable interfaces and storage

Design small typed contracts with explicit capabilities; map onto existing classes wherever possible. Names below are semantic proposals, not claims that APIs already exist:

- `PreparedPhysicalPoint`: catalog lock/metadata, derived circuit/receipt, raw DEM, sample identity, ordered detectors/observables, endpoint, temporal and spatial view maps.
- `PreparedDecoderModel`: full detector/observable incidence, physical priors, weights, full-to-view rows, declared decomposition/merge policy and candidate-column map; distinguish canonical physical model from approximate inference model.
- `OpenObservation`: only `visible_bits` in declared order plus static schema, condition and RNG context. `ClosedObservation`: complete diagnostic detector bits. Keep raw truth and hidden bits on separate evaluator/training label side, not accessible from open scorer object or callback.
- `HardDecoder`: immutable prepared model and `decode_batch`; prediction, success/erasure, optional correction and weight, optional diagnostic metadata; capability flags for physical candidates and constrained solving. Freeze target decoder independently of scoring model.
- `ScoreEstimator`: `score_batch(observation, context)` returns a typed batch of native score, ranking direction, optional calibrated risk, optional predictions/candidate details, validity and computational cost. Fit/calibrate offline; serialize checkpoint and metadata. Observation capability may be open or closed; distinguish logits of raw O from risk of F_D. Store score by stable `sample_set_id, endpoint_id, shot_id, scorer_id, target_id`. Require identical shot set and row mappings for paired analysis.

Keep one physical sampling pass per condition; compute label once, reuse samples and features across candidates. Do not create a new file format casually: extend existing Zstd/NPZ packed shard format with versioned manifest and optional columns, atomic commits and deterministic replay. Record physical population sizes and inclusion probabilities for selected shards. Provide schema validation and an archive reader. Separate preparation, sample, label, score, train, evaluate, analyze and diagnose stages, reusing existing CLI where possible (`sample`, `decode`, `run`, `resume`, `analyze`). Add missing commands/subcommands, with explicit dry-run and resume support. Do not store complete dense float tensors or full correction arrays by default; keep compact truth, scores, IDs, weights and selected diagnostic examples. Read chunk-wise; cache root features with provenance including inference model and decoder options. End-to-end I/O must operate without TeX; plotting optional, use existing plotting infrastructure.

## 5. Eventual qec-decoder-sim adapter

The inspected `qec-decoder-sim` has public `prepare_source`, `prepare_view`, `compile_decoder`, `DemMatrixSpec`, `build_dem_matrices`, and schema-4 prepared campaign interfaces. Its adapters receive `PreparedView` and return `DecoderBatch`; protocol 2 adds `DecodeContext` for stable shot IDs/RNG. It already stores per-shot predictions, correction weights and typed metadata, reads committed Parquet through public APIs and supports relocatable catalog locks. See its README and `docs/development/platform_integration/campaign.md` and catalog `docs/qec_decoder_sim.md`.

Keep post-selection as an analysis of physical shots, target labels and scores rather than embedding a simulator-specific assumption into a neural package or ordinary decoder adapter. Write `docs/future_qec_decoder_sim_integration.md` describing a future extension of the prepared-view model with temporal visibility and ordered hidden rows, a target registry, score estimator adapters (including composition of baseline + virtual constraints + CNN), per-shot score columns/sidecars, acceptance/calibration and weighted analysis. Provide a small JSON/schema and interface mapping, ideally a synthetic example showing that the current data can be consumed without regenerating circuits or changing logical ordering. Its current native `DecoderBatch` API returns predictions/weights, not necessarily full error configurations or arbitrary constrained decoding: future capability extension may be required for virtual completion. Do not assume it is already implemented. Do not modify or run production jobs in qec-decoder-sim now. Keep reusable algorithms free of simulator filesystem/CLI dependencies so later port is mechanical.
