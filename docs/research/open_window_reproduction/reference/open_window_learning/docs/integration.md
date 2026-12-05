# Integration with the cultivation memory simulator

This package is the neural-confidence extension of the earlier
`cultivation_swim.memory` experiments. It has its own dependencies and data
schema so that historical gap results can be preserved unchanged.

Install this package in the chosen environment, then install the dispatcher:

```bash
python -m pip install -e /path/to/open_window_learning
python /path/to/open_window_learning/scripts/install_legacy_bridge.py /path/to/cultivation_repository
python -m cultivation_swim.memory.neural sample --help
python -m cultivation_swim.memory.neural train-hybrid --help
```

The bridge dispatches to the same modules used by the standalone experiment;
there is no second implementation of the algorithms. It was installed and
its CLI exercised in the restored cultivation memory repository during this
study. The preceding package's circuit builder stores only Z detectors.
The new builder retains X and Z detectors, which allows learning physical
cross-sector noise correlations. Existing Z-only records must not be treated
as full-CSS neural inputs. New runs use the new builder through this bridge.

The old memory package uses older NumPy constraints. Use a separate neural
environment and put the existing repository's `src` directory on PYTHONPATH
if those legacy dependencies cannot coexist. The bridge itself imports only
the requested new module. Cultivation circuit labels and a trained
cultivation-specific checkpoint are separate from the memory experiments
reported here; this extension does not relabel memory results as cultivation
performance.
