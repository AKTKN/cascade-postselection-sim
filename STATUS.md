# Status

All four implementation phases are available locally and in the public repositories.
The simulator is independently installable with the decoder package. The canonical
`cascade_postselection` environment supports CPU and CUDA wheel selection. Resource
preparation checked the released CS13, C14, C14p, C6 and C6p weights and the Relay
BB72 circuit. No production job or training run was submitted.

## Verified locally

- `bash scripts/bootstrap.sh cpu` and `bash scripts/prepare_resources.sh` completed.
- `conda run --no-capture-output -n cascade_postselection python -m pytest -q` passed
  18 simulator tests and 8 decoder tests in their respective repositories on Python 3.12.16,
  Stim 1.16.0, and PyTorch 2.11.0+cpu. The simulator tests cover the YAML schema, reference
  boundaries, hidden-data isolation, independent gap enumeration, packed storage, replay,
  worker reordering, interruption recovery, and launcher failure propagation.
- Both wheels and CLI commands ran from outside the checkouts. The local launcher, PBS CPU
  launch, PBS GPU resume, and submission dry run worked under a mocked PBS environment.
- Zstd level 15 stored 65,536 BB72 raw shots in two shards totaling 2,651,783 bytes,
  from a 3,670,016-byte bit-packed payload. The measured writer time was 0.605 seconds
  including shard assembly and atomic publication, or about 5.8 MiB/s of packed input.

| Bounded CPU config | Shots | Result |
| --- | ---: | --- |
| `smoke_surface.yaml` | 64 | Both neural and class-constrained gap views completed, with plots |
| `reproduce_surface.yaml` | 32 | CS13 closed and PyMatching completed |
| `reproduce_bb72.yaml` | 32 | C14 uniform closed completed |
| `bb72_confidence_fig5.yaml` | 64 | C14p fitted confidence and reliability scan at (p=0.0055) |
| `paired_open_closed_surface.yaml` | 32 | CS13 recorded 0 closed and 14 open block errors |
| `paired_open_closed_bb72.yaml` | 64 | C14p recorded 6 closed and 47 open block errors |

The counts are bounded validation results. The exact Fig. 5 confidence aggregation and
parts of the original-paper noise convention remain unresolved. CUDA, a real PBS
scheduler, and paper-scale statistical reproduction remain unverified. See the
[reproduction profiles](docs/reproduction.md) and [cluster guide](docs/cluster.md).

## Publication figures and 50,000-attempt smoke

- `bash scripts/check_plotting.sh` exported a synthetic PDF/PNG pair with rsmf 0.2.1,
  Matplotlib 3.10.7, pdfTeX, and pdftocairo. All 30 simulator tests passed with
  `conda run --no-capture-output -n cascade_postselection python -m pytest -q`.
  Tests cover TeX escaping, manuscript sizing, realized-abort ties, undefined
  conversions, compatible sweep grouping, and operation without TeX when figures
  are disabled.
- `bash scripts/prepare_resources.sh` and
  `bash scripts/run_simulation.sh configs/smoke_plotting_50k.yaml` completed.
  Released C6p ran on CPU with Torch FP32 and the BB72 `depspam_fm` profile at
  `p=0.0055`. The run committed 50,000 attempts in 196 chunks and 98 paired shards.
  Inference took about 50 minutes.
- `bash scripts/smoke_plotting_50k.sh` generated and verified the final artifacts.
  The verifier replayed all detector and label rows, rechecked saved logits from the
  frozen checkpoint on three batches, and recomputed the accepted/error counts.
  The physical plot uses the actual simulated point. Multi-point grouping was tested
  with explicitly synthetic summaries.

| View | Block errors over all attempts | Block errors at 50% realized acceptance |
| --- | ---: | ---: |
| Cascade, closed boundary | 7,641 / 50,000 | 26 / 25,000 |
| Cascade, open window | 42,035 / 50,000 | 18,658 / 25,000 |

At 1% realized acceptance, closed inference had zero failures in 500 accepted shots.
The upper endpoint of its 95% Clopper–Pearson interval was 0.00735. The physical
comparison at `p=0.0055` was 0.002314 closed and 0.027065 open per logical qubit
per configured round under Cascade Eq. (1).

The ignored `runs/smoke_plotting_50k/` directory contains `postselection`,
`reliability`, and `physical_error` in PDF and 300 dpi PNG, plus
`analysis.json` and `physical_error.json`. PDFs and PNGs were inspected at
their rsmf sizes of 3.42 inches for the LER figures and 7.08 inches for the
reliability grid. See the [plotting guide](docs/plotting.md) for exact metrics,
TeX setup, display configuration, and manuscript inclusion.

## Local open-window integration

The open-window integration adds the fixed closed-decoder failure
target, catalog lock replay, shared physical datasets, generic forced gaps,
legacy checkpoint inference, and weighted case-control training.
See [implementation and evidence](IMPLEMENTATION_REPORT.md) for the archived
d=11 comparison and the bounded local surface, color and BB72 results.
