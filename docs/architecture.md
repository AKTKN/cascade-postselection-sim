# Simulator architecture

`circuits` constructs the physical circuit and resolves detector measurement-record dependencies.
`sampling` assigns fixed chunk IDs and Stim seeds. `decoders` projects each batch before open
inference and computes failures against native labels. `gaps` supplies a separate surface
class-constrained decoder. `execution` coordinates sampling, inference, and writes.
`storage` reads and writes atomic shards. `analysis` consumes committed scores.

One persistent `spawn` pool samples chunks when `workers > 1`. The coordinator keeps one
model, device context, and output writer. The configured in-flight cap covers outstanding
samples and any completed samples waiting for their turn. It also enforces an estimated
host array buffer cap. The model, compression codec, and worker process overhead consume
additional memory. Each shard covers a fixed group of chunks. The final chunk may be short.

## Stages

```bash
conda activate cascade_postselection
cascade-postselection validate configs/smoke_surface.yaml
cascade-postselection build configs/smoke_surface.yaml --output runs/export
cascade-postselection sample configs/smoke_surface.yaml --output runs/samples
cascade-postselection decode configs/smoke_surface.yaml --samples runs/samples --output runs/decoded
cascade-postselection run configs/smoke_surface.yaml
cascade-postselection resume runs/smoke_surface
cascade-postselection analyze runs/decoded --acceptance 1 .95 .5 --threshold 0 1
```

The Python entry points are `load_config` in `cascade_postselection.config`,
`validate`, `build`, `sample`, `decode`, `run`, and `resume` in
`cascade_postselection.execution`, and `analyze` in `cascade_postselection.analysis`.
Standalone decode requires the same physical circuit, master seed, total shots, and chunk size
as the source. It can change the inference and visibility setup, output directory and shard size.

## Files and replay

A run writes `config.yaml`, one `circuit.stim`, and `circuit.json` with observation bounds
and the target. `run.json` tracks completed chunks, timing, errors, the selected checkpoint
and runtime versions. Each `shards/*.npz.zst` is a standard NumPy ZIP archive inside a
Zstandard frame. Binary columns are packed little-endian. Soft arrays retain float32 logits
and float64 gaps. The archive's `__metadata` contains row ranges and original packed shapes.
Use `cascade_postselection.storage.read_shard` for decoded arrays or use Zstd and NumPy directly.

After atomically publishing a shard, the writer commits its completion record. Resume checks
the scientific configuration, checkpoint file identity, circuit, and versions. A shard
published just before interruption is recovered by its row range and statistics. Its writing
duration is unavailable and counted separately. Worker count or the in-flight cap can be
changed through `resume --config`. Stim replay assumes the same Stim version and platform.

Analysis reports exact binomial intervals, empirical errors per accepted shot, confidence
distributions, reliability, and paired prediction/logit differences. All tied scores at a
cutoff are retained, so realized acceptance can exceed the requested value. A zero-error
point carries its binomial upper bound. The paper's per-logical-qubit/per-round conversion
is available as a named comparison field. Analysis retains one scalar score and failure flag
per shot per ranking and uses temporary sorting space.

Publication rendering starts after numerical analysis. `plot_data` builds
scientific labels, abort coordinates, and sweep comparisons from saved data.
`plotting` invokes a separate headless rsmf/PGF process. Display YAML never enters
simulation configuration or resume signatures.
