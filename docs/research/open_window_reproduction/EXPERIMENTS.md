# Experiment log

Original source e669a2b38649d42c2a6b348eb90a2dca3f5d3de9. Checksummed extraction
and all generated artifacts are under the simulator's ignored `resources/`
and `runs/open-window-reproduction/` directories.

- The original evaluation recomputed four model inferences across six window
  lengths on archived validation and test records. The original score cache
  carries both the B18/b6/M30 Caliper and virtual-gap results. The integration
  check recomputed both scores and four model outputs for 64 selected records
  per length.
- One original physical test chunk was replayed per window, plus the first
  L2 extension chunk. All 140,000 physical shot counts and failure counts
  matched their manifests. The exact historical selected visible bits and
  labels were reproduced for 992 selected rows across these chunks.
- Fresh surface validation and test each used 2,048 shots per d3 endpoint and
  1,024 shots per d11 endpoint. Validation and test master seeds were 634192
  and 987142, respectively. Color and BB72 each used 64 per split. A second
  d11 L2 scoring configuration added Caliper using the existing dataset.
- Four bounded retraining recipes executed steps 1-3 and resumed at 4-6
  with batch size 24, seed 439178 and AdamW learning rate 1e-5. An
  uninterrupted Joint run produced bit-identical six-step weights.
