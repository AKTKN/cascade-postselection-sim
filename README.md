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
