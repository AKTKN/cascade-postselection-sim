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
scheduler, and paper-scale statistical reproduction remain unverified. The next run is
a frozen-model paired comparison with a larger predefined shot budget. Use the
[reproduction profiles](docs/reproduction.md) and [cluster guide](docs/cluster.md).
