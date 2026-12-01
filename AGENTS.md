# Simulator scope

Use the `cascade_postselection` Conda environment. Run `conda run -n cascade_postselection python -m pytest -q`.
This package owns circuit adapters, sampling, run execution, storage, and statistical analysis. Cascade architecture,
checkpoint loading, and tokenization belong to the sibling decoder package.

Sample each physical shot once. Derive visibility from measurement dependencies. Pass only projected detector
columns to open inference and keep native observable labels exclusively on the evaluation side. Retain
zero-detector logical mechanisms in projected matching models. Keep completed shards paired and deterministic.

Scope covers finite memory windows, frozen-weight transfer, and released Cascade reproduction. Streaming,
cultivation, open-window training, and production sweeps are outside this implementation.
