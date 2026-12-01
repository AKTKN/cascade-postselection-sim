# Single-node PBS/Torque runs

On a login or development machine, clone the simulator and decoder as siblings and choose
the environment variant appropriate for the compute node.

```bash
bash scripts/bootstrap.sh cpu      # or: bash scripts/bootstrap.sh cuda
bash scripts/prepare_resources.sh
```

The scripts find Conda on `PATH` and in common Anaconda/Miniconda/Miniforge directories.
Set `CASCADE_CONDA=/path/to/bin/conda` or `CONDA_BASE=/path/to/conda` for a site
installation. If needed, install [Miniforge](https://github.com/conda-forge/miniforge)
in a user-owned prefix and point `CASCADE_CONDA` there. Bootstrap creates or updates the
`cascade_postselection` environment. The CUDA variant selects the PyTorch 2.11 CUDA 12.8
wheels and requires a compatible NVIDIA driver.

Use the same YAML for local runs and PBS jobs. `--resources` replaces the site's node
request. Set `--cpus` to match the requested CPU count and the YAML's worker and inference
thread settings. The scripts default OMP, MKL, OpenBLAS and NumExpr to one thread each.
`execution.threads` controls Torch. On a GPU job use one CUDA device. The scheduler's
`CUDA_VISIBLE_DEVICES` takes effect unless overridden with `--gpu-device`.

```bash
bash scripts/submit_pbs.sh --dry-run --cpus 8 --config configs/reproduce_bb72.yaml
bash scripts/submit_pbs.sh --queue workq --cpus 8 --mem 24gb --walltime 08:00:00 \
  --config configs/reproduce_bb72.yaml
bash scripts/submit_pbs.sh --gpu --resources 'select=1:ncpus=8:ngpus=1' --cpus 8 \
  --config configs/reproduce_bb72.yaml
bash scripts/submit_pbs.sh --cpus 8 --resume runs/reproduce_bb72
```

Set the YAML's CUDA settings before the GPU submission. Direct `qsub` can pass
`CONFIG_FILE` or `RESUME_RUN` via `-v`. The wrapper submits from the checkout so PBS records it as
`PBS_O_WORKDIR`. The wrapper routes stdout and stderr to `logs/` by default. CPU and GPU
templates invoke the same CLI, and job failures retain the CLI exit status.

## Compute nodes without network

Prepare the environment and resources on a connected login node if the compute nodes
share its filesystem. For a portable install, build both project wheels on a connected
machine with the same platform and Python minor version.

```bash
conda run -n cascade_postselection python -m pip wheel --no-deps --no-build-isolation \
  -w results/wheels . ../cascade-decoder
```

Install the wheels on an already prepared Python 3.12 environment of the same name,
with `python -m pip install --no-index --no-deps results/wheels/*.whl`. Transfer the
checkpoint and BB72 circuit files from `resources/` and the desired configs/scripts.
For a separate host without the dependencies installed, transfer a prepared Conda
environment or a platform-matched dependency wheelhouse. Unpack/copy resources before
submission and keep the absolute paths from an interrupted run available when resuming.
PBS jobs perform neither dependency installation nor downloads.

## Plot on a machine with TeX

Compute jobs run the simulation CLI and can produce numerical analysis with
`bash scripts/analyze.sh RUN_DIRECTORY --no-plots`. Copy the committed run and
its numerical summary to a plotting machine, then use
`cascade-postselection plot RUN_DIRECTORY` and the physical-sweep wrapper.
Check the plotting dependencies by rendering a figure with
`bash scripts/check_plotting.sh`. See the [publication plotting guide](plotting.md)
for the LaTeX engine, package, and rasterizer requirements.
