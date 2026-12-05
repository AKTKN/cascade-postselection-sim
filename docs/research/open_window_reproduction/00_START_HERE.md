# Open-window QEC post-selection: implementation handoff

Date: 2026-12-05. Intended executor: Codex app connected to WSL, with `cascade-postselection-sim` as the main local workspace. This handoff specifies implementation and experimental reproduction, not a claim that the integration already exists.

## Objective and completion boundary

Reproduce the previous d=11 experiment in the existing simulator, preserve the old result as an immutable reference, and establish a circuit-catalog-driven, decoder-independent post-selection platform in which old and new scoring models are interchangeable on the same physical shots. Complete the reference reproduction, generalized virtual/forced-gap baselines, and cross-family smoke checks before proposing new neural architectures. The scientific objective for later research is to reduce the gap to conventional closed-boundary post-selection at short windows, especially L=1,2,4. The first campaign is an infrastructure and reproduction milestone, not an unrestricted optimization loop.

## Inputs and workspace

Use the owner's existing checkouts. The names below are expected siblings, not hardcoded absolute paths. Discover actual paths in WSL. Main checkout is writable, decoder checkout is writable for neural changes; the other three are read-only references/dependencies in this milestone.

```text
research/
  cascade-postselection-sim/       # main workspace; orchestration and experiments
  cascade-decoder/                 # model implementation and training components
  qec-benchmark-catalog/           # authoritative circuit source
  decoder-confidence/              # forced-gap reference; read-only
  qec-decoder-sim/                  # future integration reference; read-only
```

Place the separate original `open_window_learning_d11_2026-12-04.zip` and this ZIP in a local directory accessible to WSL. The preferred destination for extracted reference data is `cascade-postselection-sim/resources/legacy/open_window_learning_d11/open_window_learning/`. Preserve the original archive. The ZIP distributed with this handoff contains specifications and selected original Markdown references, NOT the 187 MB archive of checkpoints/data/source. If Codex attachment access does not expose ZIP bytes in WSL, use the local downloaded copies and tell Codex their paths. Do not invent their locations. The legacy archive may be available in an already extracted form; verify its release manifest instead of extracting a second copy.

Read the documents in this order:

1. `01_SCIENTIFIC_CONTRACT.md` -- exact targets, visibility, comparability, statistical objective.
2. `02_ARCHITECTURE_AND_CATALOG.md` -- repositories, catalog resolution, terminal transform, APIs, future integration.
3. `03_VIRTUAL_FORCED_GAP.md` -- algorithm, candidate semantics, solver capabilities, Wills/reference mapping, tests.
4. `04_REPRODUCTION_AND_MODEL_PORT.md` -- archived artifacts, commands, models, data, success criteria.
5. `05_EXPERIMENT_PROTOCOL.md` -- common experiment matrix, analysis, cross-family validation, budgets.
6. `06_MULTI_AGENT_EXECUTION.md` -- ownership, milestones, local setup, gates and completion criteria.
7. `07_REPOSITORY_AND_SOURCE_REGISTER.md` -- inspected source identities and links.
8. `reference/` -- selected unmodified Markdown from the previous experiment. The complete original archive is authoritative for exact source, seeds and implementation details.

Start Codex with `CODEX_START_PROMPT.md` (also provided separately). Copy this documentation bundle under a versioned `docs/research/open_window_reproduction/` directory after review. Do not overwrite the current root AGENTS.md with a long scientific spec. Instead amend each writable repository's AGENTS.md to allow the newly authorized scope, reference the relevant documents, and retain its other invariants. Record decisions and deviations in a persistent experiment log. Local commits on dedicated feature branches are allowed; no remote writes, automatic pushes, destructive resets, or uncontrolled deletion.

## Priority ordering

P0: inspect actual local code/inputs and reproduce archived evidence; freeze scientific and API contract.
P1: implement the catalog provider, boundary metadata, and generic forced-gap/virtual-gap scoring.
P2: port legacy neural scores, datasets, evaluation, and run reproducible local comparisons on matched d=11 data.
P3: run bounded color-code and BB code capability/smoke experiments, with a real constrained decode where supported; document unsupported decoder/schedule combinations explicitly.
P4: optional replay of archived adaptive policy after the static milestones pass. Design the future adapter into qec-decoder-sim, but do not implement the migration now.

No new model search, architecture redesign, publication-scale unrestricted sweep, or claim of dominance is required for this handoff. A completed baseline with negative results is valid. Do not conflate inability to afford a long training run with implementation failure. Complete all bounded work and report each unexecuted stage with a concrete reason and command.
