# Source register and repository inspection notes

Inspection date: 2026-12-05. This register distinguishes the checked GitHub state, the historical archive, and the proposed implementation. The listed Git commits are the default-branch HEADs returned by the GitHub connector during preparation. The local WSL checkouts may be newer, older or dirty; record their actual identities and reconcile differences before modifying code. No remote repository was modified in preparing this handoff.

## 1. Repository register

| Repository | Inspected main HEAD | Role in this milestone |
|---|---|---|
| [AKTKN/cascade-postselection-sim](https://github.com/AKTKN/cascade-postselection-sim) | `51c58161e1b7637e4861acf63187f8552a0cc8a9` | Main writable workspace, scientific orchestration, catalog-backed sample/label/score/analysis |
| [AKTKN/cascade-decoder](https://github.com/AKTKN/cascade-decoder) | `33e1c1750fc63562e0b51884f19f1e63f4f7fc40` | Writable editable dependency; neural implementation and training components |
| [AKTKN/qec-benchmark-catalog](https://github.com/AKTKN/qec-benchmark-catalog) | `21c784829d33a489a3ee350652865293ab7d5b14` | Read-only authoritative circuit source and provenance |
| [AKTKN/decoder-confidence](https://github.com/AKTKN/decoder-confidence) | `92e71aecb8fad3cea5c6d909876a95069e99201f` | Read-only forced-gap reference; solver adapters and tested semantics |
| [AKTKN/qec-decoder-sim](https://github.com/AKTKN/qec-decoder-sim) | `2cd4c672c0aef7a5bfde666969e120e1e7254891` | Read-only future integration target; public benchmark and decoder contracts |

The previous conversation inspected the Cascade repos' README, STATUS, AGENTS, environment/build files, architecture and experiment-contract documents, and reproduction/bootstrap commands. The current handoff uses those existing contracts, plus the catalog, confidence and decoder-simulator sources inspected for this task. In particular the Cascade repos' original AGENTS scope excludes open-window training; the owner has now explicitly authorized that extension. Existing released-checkpoint reproduction must remain intact.

### Catalog references

- [README](https://github.com/AKTKN/qec-benchmark-catalog/blob/21c784829d33a489a3ee350652865293ab7d5b14/README.md), [API](https://github.com/AKTKN/qec-benchmark-catalog/blob/21c784829d33a489a3ee350652865293ab7d5b14/docs/api.md), [presets](https://github.com/AKTKN/qec-benchmark-catalog/blob/21c784829d33a489a3ee350652865293ab7d5b14/docs/presets.md), [sources](https://github.com/AKTKN/qec-benchmark-catalog/blob/21c784829d33a489a3ee350652865293ab7d5b14/docs/sources.md), [consumer integration](https://github.com/AKTKN/qec-benchmark-catalog/blob/21c784829d33a489a3ee350652865293ab7d5b14/docs/qec_decoder_sim.md).
- Confirmed public `Catalog.open`, `describe`, `resolve`, `materialize`, `load`, `validate`, bundle `export` and `load_lock`. Catalog metadata records source identity; a `DemBundle` does not contain a physical circuit. Catalog refuses unsupported selections; do not add a silent fallback in the consumer.
- Confirmed recipe IDs and minimum-round distinctions for Stim surface, Clorco superdense color, color-code-stim superdense and Gong BB (including all-detector variant). Exact accepted parameter keys/domains must be resolved against installed version. Gong BB72/144/288 constructions preserve native logical order and noiseless final destructive readout. The old d11 Stim generator's terminal-noise removal is a separate experiment-specific consumer transform, not a verified catalog recipe.

### Forced-gap references

- [README](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/README.md), [ARCHITECTURE](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/ARCHITECTURE.md), [AGENTS](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/AGENTS.md), [FUTURE](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/FUTURE.md).
- Relevant inspected code: [`_decoder_adapter.py`](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/src/decoder_confidence/decoding/_decoder_adapter.py), [`_constraints.py`](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/src/decoder_confidence/decoding/_constraints.py), [`_forced_gap.py`](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/src/decoder_confidence/decoding/_forced_gap.py), [`_wills_reproduce.py`](https://github.com/AKTKN/decoder-confidence/blob/92e71aecb8fad3cea5c6d909876a95069e99201f/src/decoder_confidence/decoding/_wills_reproduce.py).
- Verified code/doc semantics: ordinary decode, one forced run per logical observable, original-weight computation, distinct-logical-class candidate selection, Relay-specific nonconvergence policy, optional high-weight row splitting in the generalized metric. The pinned repository documents a best-of-legs rather than all-legs candidate limitation. It also documents missing real-backend test coverage in parts. The new virtual-closure algorithm must verify physical candidate/hidden-parity reconstruction and constraint satisfaction rather than importing confidence values indiscriminately.
- Respect the repository's AGENTS test instructions; Gurobi opt-in and licensed solver calls are not allowed by default for this local implementation task.

### Future decoder-simulator references

- [README](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/README.md), [portable campaign guide](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/docs/development/platform_integration/campaign.md), and the catalog consumer integration above.
- Public `prepare_source`, `prepare_view`, `compile_decoder`, `DemMatrixSpec`, `build_dem_matrices`, `ExperimentSpec`, `DecoderBatch`, `DecodeContext` and prepared schema-4 campaign contracts guide the future adapter. A decoder's logical predictions/weights alone do not establish support for virtual hidden completion or forced physical candidates. New optional capability interfaces may be needed later. Do not claim the proposed post-selection module already exists in that platform.

## 2. Scientific references

1. Adam Wills, Theodore J. Yoder, Isaac Chuang, *Forced Gap Post-Selection for Quantum LDPC Codes and their Operations*, arXiv:2605.20346 (2026). [Abstract and version history](https://arxiv.org/abs/2605.20346). The accessible abstract confirms baseline decoding, per-observable forced reruns and the use of candidate likelihood gaps. The pinned `decoder-confidence` source gives the concrete reference implementation and documents deviations. The full v2 HTML was not accessible during preparation; Codex should obtain/read the actual paper (including methods and Appendix A) and compare the selected profile and candidate pooling before making a paper-exact reproduction claim. Do not infer hyperparameters from the abstract.
2. Rohan Mehta et al., *The practical cost of magic state cultivation*, arXiv:2610.06828 (2026). [Paper](https://arxiv.org/abs/2610.06828), [authors' data repository](https://github.com/rohanmehtagithub/MSC-data). The previous archive uses its own B18/b6/M30 matching-update implementation, not a verified exact implementation of the authors' decoder. Use the archive's `docs/caliper_large.md` and source for reproduction.
3. *Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation* (Cascade), arXiv:2604.08358. [Paper](https://arxiv.org/abs/2604.08358). Preserve the released checkpoint path in the sibling `cascade-decoder` repository. Historical TimeChannelCNN and residual models are compact finite-window architectures inspired by Cascade/Rapids, not the published architecture or FPGA implementation.
4. Mishima et al., adaptive window decoding based on spatiotemporal complementary gap; the user's earlier discussion motivated hidden-sector marginalization. The first implementation does not depend on reproducing that paper's complete window algorithm. Read the exact relevant prior reference before adding a new baseline or claiming equivalence.

The central formal and numerical record for this implementation is the user's prior archive and attached report, not a new literature-derived experiment. The exact probability/target definition and archived baseline results are reproduced in documents 01 and 04. Archive copies under `reference/` are unchanged source documents; they may contain original relative links that resolve only inside the complete legacy package. Use the original archive for source code, datasets, checkpoints, manifests and tests.

## 3. Assumptions and verification boundary

- The Markdown handoff was prepared by inspecting GitHub and the legacy archive. No local WSL access or new training/test execution was performed during its preparation. The proposed API names and YAML are specifications to reconcile with the existing code, not implemented capabilities.
- The planned split between writable repos and read-only dependencies, local branch strategy, suggested bounded pilot resource caps, and priority of static reproducibility over adaptive policy are design decisions of this handoff. Codex should follow them while adapting to actual local resources and package contracts.
- The original 187 MiB archive is deliberately not duplicated in the Markdown ZIP. It remains a required separate input for frozen inference/data reproduction. No full raw physical training population is promised; inspect its manifests and retained selected arrays.

## 4. Original artifact integrity

- `open_window_learning_d11_2026-12-04.zip`: 195,974,723 bytes, SHA-256 `79ce23d0ae4c92cd0989d8045c47568569c32acd549da2adbaf79714abcc0eae`.
- `report_ja(2).md`: 25,990 bytes, SHA-256 `45942dd45d48ca6bdcd87a847d20a400d8cdd8983364625355f9b70cb51ce817`; exact byte copy included as `reference/report_ja_original_attachment.md`.
- `reference/open_window_learning/` contains the original archive README, report and Markdown design documents, copied without editing. Relative links to code/data require the original archive.

| Reference file | SHA-256 |
|---|---|
| `reference/open_window_learning/README.md` | `12c229ae8d24972c51afcd3038b308b71537adc1c6d40bf0d030aeafc5e84c7c` |
| `reference/open_window_learning/docs/adaptive_method.md` | `8ffcd898e115bc685605a3dc53fe411dc6dbe41a3ade9755c7f2f287f0eddd7d` |
| `reference/open_window_learning/docs/bounded_d5.md` | `294c61b582b6c8f59dfa8d76698d82a4f1578c000efee307af86177f1fd7610d` |
| `reference/open_window_learning/docs/caliper_large.md` | `84515bb0511ac485a5d5051ba1f591d22b6d8a06dcf3a3df7e380e6b81a08265` |
| `reference/open_window_learning/docs/d11_data.md` | `c90bcdc10c398deb424d4b53980efe1c3afd52e99f806d4ebc190cd8e42dd5e5` |
| `reference/open_window_learning/docs/data_format.md` | `9aacfdb1e75dd47cf8b193f45fc2e3030cc9cf5e8857d6165a9f79b0a03dcb89` |
| `reference/open_window_learning/docs/final_review.md` | `26b3a9f86c14c17e8e161d2293b1bfe131979dca1b516ccdf390862d5519b662` |
| `reference/open_window_learning/docs/integration.md` | `4e0c3d218f34c0eabead5297af30a27d8dc20c4c6f90022ea8a46a9d702b930a` |
| `reference/open_window_learning/docs/large_protocol.md` | `97b287fb9aac2c15b87cc7ee6c09591eccd69ee49e7755e32adbbde736692350` |
| `reference/open_window_learning/docs/neural_architecture.md` | `9ffacf14282e03324c1f661f1a9805fba6908638d868a75f5776c14dd06356a1` |
| `reference/open_window_learning/docs/protocol.md` | `6d2828ceabfa8422db88dbb384215755decdece23fac540a0bece25a9339b938` |
| `reference/open_window_learning/docs/scientific_formulation.md` | `06a35ce3e04419cc789835e413295796135146dc208d10a476084d8e09aa7936` |
| `reference/open_window_learning/docs/sources.md` | `5ae6fc87f9bf6922075b192e6042f830fb645b0529a516956fa2e933d3c32fab` |
| `reference/open_window_learning/docs/theory.md` | `fdf42e93871cadbea0a12a34d3554b63bf71f5f534e5a536ac4bca8c51e64fe9` |
| `reference/open_window_learning/report_ja.md` | `45942dd45d48ca6bdcd87a847d20a400d8cdd8983364625355f9b70cb51ce817` |
| `reference/report_ja_original_attachment.md` | `45942dd45d48ca6bdcd87a847d20a400d8cdd8983364625355f9b70cb51ce817` |
