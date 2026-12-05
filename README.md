# Cascade finite-window post-selection

Sample a native quantum memory experiment once, evaluate the same frozen Cascade checkpoint
on complete and decision-time detector observations, and compare empirical post-selection risk.
The independently installable neural decoder is in [cascade-decoder](https://github.com/AKTKN/cascade-decoder).

Clone both repositories as siblings. From this repository, create or update the dedicated Conda
environment and run the bounded CPU example.

```bash
bash scripts/bootstrap.sh cpu
bash scripts/run_simulation.sh configs/smoke_surface.yaml
bash scripts/analyze.sh runs/smoke_surface
```

Released checkpoint runs use resources prepared on a login or development machine.

```bash
bash scripts/prepare_resources.sh
bash scripts/run_reproduction.sh configs/reproduce_surface.yaml
bash scripts/run_reproduction.sh configs/reproduce_bb72.yaml
bash scripts/run_reproduction.sh configs/bb72_confidence_fig5.yaml
bash scripts/run_reproduction.sh configs/paired_open_closed_surface.yaml
bash scripts/run_reproduction.sh configs/paired_open_closed_bb72.yaml
```

- [Configuration and observation contract](docs/experiment_contract.md)
- [Pipeline, storage, and Python stages](docs/architecture.md)
- [Reproduction profiles and training](docs/reproduction.md)
- [PBS/Torque and offline setup](docs/cluster.md)
- [Validation status](STATUS.md)

## Publication figures

Standard analysis exports manuscript-sized PDF and 300 dpi PNG figures. Verify
the headless TeX toolchain with `bash scripts/check_plotting.sh`. The renderer
can be run later from saved reports, and numerical analysis supports `--no-plots`.

```bash
bash scripts/prepare_resources.sh
bash scripts/smoke_plotting_50k.sh
```

See the [plotting guide](docs/plotting.md) for display settings, physical sweeps,
metric definitions, and the 50,000-attempt CPU smoke workflow.

## Local open-window failure prediction

The open-window runner ranks failure of a fixed downstream decoder on a
catalog-backed memory circuit. The scorer sees only detectors whose measurement
records exist at the decision. Closed-gap scoring and native observable truth
are evaluated offline. The released Cascade reproduction uses its existing
native-observable path.

With the sibling `qec-benchmark-catalog` on the Python path or installed in
`cascade_postselection`, run:

```bash
python -m cascade_postselection.cli prepare-window configs/open_window_surface.yaml
python -m cascade_postselection.cli run-window configs/open_window_surface.yaml
```

`run-window` resumes compatible shards. Use the same `dataset` path and a
different `output` path to compare another scorer on the original physical
shots and labels. For evaluation, fix policies on validation with
`freeze-window VALIDATION --policy POLICY.json`. Run a matching test config
with a different master seed and dataset path, then use
`evaluate-window TEST --policy POLICY.json --output ANALYSIS`.

Install LDPC for `bplsd` or `bposd`, and Relay-BP for the optional `relay` profile.
`cnn` requires a compatible historical surface checkpoint. To use
`caliper_b18_b6_m30`, put the verified original archive's `src/` on
`PYTHONPATH` with Numba installed. The simulator also exposes
`register_open_scorer` for Python callers with their own visible-only scoring
function. See the [implementation report](IMPLEMENTATION_REPORT.md) for
training, reproduction commands, and the measured results.
