# Cascade reproduction profiles

The implementation follows the public CoDecoder reimplementation at
`542c45dd675e7c17197424398b24913179ced71f`. The original paper describes the Cascade
architecture, three-stage curriculum, and the Fig. 5 BB72 experiment. The public
reimplementation provides executable noise conventions and checkpoints. [Cascade paper](https://arxiv.org/html/2604.08358v1),
[CoDecoder lineage](https://github.com/a85tract/CoDecoder/blob/542c45dd675e7c17197424398b24913179ced71f/training/LINEAGE.md)

| Configs | Checkpoint or model | Physical endpoint and default visible window |
| --- | --- | --- |
| `smoke_surface` | Tiny Cascade, seed 7 | Stim rotated X, 3 noisy syndrome rounds, readout flip probability (p). All 3 rounds visible |
| `reproduce_surface`, `paired_open_closed_surface` | CS13 `final_ema.pt` | Legacy rotated X at (p=0.006). 12 visible noisy syndrome rounds, an ideal 13th round and ideal final X readout |
| `reproduce_bb72` | BB72 C14 | Relay uniform at (p=0.0055). 6 visible noisy syndrome rounds, ideal final X readout |
| `bb72_confidence_fig5`, `paired_open_closed_bb72` | BB72 C14p | Fitted `depspam_fm` at (p=0.0055). 6 visible noisy syndrome rounds, final X readout with depolarization and flips |

CS13 has 2,184 native detectors and 1,932 visible detectors by default. BB72 has 432 native
detectors and 396 visible detectors. The targets are the native memory flips, including
fitted BB72 readout noise when selected. The uniform and fitted BB72 profiles use the same
Relay circuit schedule. The fitted model includes extra preparation and measurement
depolarization and a noisy final readout. The exact original-paper circuit and noise details
remain incompletely specified. [CoDecoder BB72 notes](https://github.com/a85tract/CoDecoder/blob/542c45dd675e7c17197424398b24913179ced71f/cascade/bb72/CASCADE.md)

Fig. 5(a) reports confidence versus acceptance at (p=0.0055).
`bb72_confidence_fig5.yaml` evaluates this point using CoDecoder's
`min(abs(logit))` block aggregation. The exact paper aggregation remains unspecified.
To reproduce the released evaluator's confidence scan, run that same config with a distinct
output for each (p=0.0010,0.0015,\ldots,0.0055) and the same acceptance grid. Use
`analysis.json` curves and per-observable reliability for the physical-noise comparison.
Acceptance here is per finite native-memory attempt. Record any conversion of published
per-cycle discard to a block acceptance explicitly. The example shot counts are for smoke
tests. Rare-event evaluation requires larger budgets and a selected precision/backend.
[Fig. 5](https://arxiv.org/html/2604.08358v1#S1.F5)

Use the CPU configs as starting points, or set `decoder.device: cuda:0` and
`decoder.precision: bf16`. BB72 can use `decoder.backend: triton` on CUDA.
Each physical point should have its own output directory. Use held-out samples and fixed
thresholds for a confirmatory estimate when thresholds were selected from data.

## Train the released recipe

These commands launch full training when executed. They use the original programs and
single-GPU settings documented in the argument files.

```bash
bash scripts/bootstrap.sh cuda
bash scripts/prepare_resources.sh
bash scripts/train_cascade.sh surface configs/train_cs13.args runs/train_cs13
bash scripts/train_cascade.sh bb configs/train_bb72_c14.args runs/train_c14
bash scripts/train_cascade.sh bb configs/train_bb72_c14.args runs/train_c14p \
  --family depspam_fm --run-id 201 --run C14_dfm
```

The trainers write `last.pt` and an EMA checkpoint under the supplied output directory.
Append `--resume` to continue a compatible training run. The tiny CPU tests run one
optimization step per architecture. The original CS13 release trained with two GPUs.
The single-GPU config preserves its four 832-shot microbatches per optimizer step.

| Repository | Treatment | Reason |
| --- | --- | --- |
| [CoDecoder fork](https://github.com/AKTKN/cascade-decoder) | Public fork preserving history, license and notices | Package the Cascade architectures, resources, and training entry points |
| [Relay](https://github.com/trmue/relay) | Read-only pinned BB72 Stim circuit | Native BB72 schedule and logical ordering |
| [Stim](https://github.com/quantumlib/Stim), [PyMatching](https://github.com/oscarhiggott/PyMatching) | Read-only dependencies | Physical sampling, DEM construction, and conventional baseline |
| [knill_bench](https://github.com/AKTKN/knill_bench/tree/auxiliary-system) | Workflow reference | YAML-driven runs, workers, and PBS shell pattern |

No additional upstream dependency needed an internal change.

## Publication plots from saved runs

`configs/smoke_plotting_50k.yaml` uses the released C6p checkpoint with the native
BB72 fitted noise profile, CPU Torch FP32, and the same closed and open shots.
It is a 50,000-attempt integration check. Use `bash scripts/smoke_plotting_50k.sh`
after preparing resources. The [plotting guide](plotting.md) covers physical
sweep grouping and the distinction between per-round comparison and accepted
block error metrics.
