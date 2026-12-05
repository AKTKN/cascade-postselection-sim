# Multi-agent implementation and execution plan

## 1. Operating contract

The primary Codex conversation is the coordinator. Use available subagents for concurrent investigation and disjoint implementation tasks. Do not assume every Codex client exposes a particular agent-spawning command; inspect the tools actually available in the current app. If subagents are unavailable, carry out the same work packages sequentially, with an independent review pass. Do not stop after a plan or a list of suggested changes. Implement, execute tests and bounded experiments, diagnose failures, fix them, and rerun until the applicable gates pass or a concrete external blocker remains.

The main WSL workspace is `cascade-postselection-sim`. Discover sibling paths using local Git metadata. The owner has authorized local development in the simulator and its sibling `cascade-decoder`, not remote pushes or modification of reference repositories. Preserve any preexisting uncommitted changes; do not reset, clean, force checkout or overwrite the owner's work. Record original HEAD, branch, dirty state and actual dependency paths. Create dedicated local feature branches where safe, for example `open-window-reproduction`; use isolated worktrees or disjoint file ownership for parallel changes. Do not create a second copy of huge weights or data unnecessarily. A local edit/commit is permitted; no push, PR, merge to main, force operation or cluster submission. Keep all original license and attribution notices.

Before any agent writes code, coordinator reads all governing AGENTS.md files, inventories current interfaces, and amends only obsolete scope exclusions in the two writable repos. Link to the handoff documents and retain existing invariants. Do not replace the entire AGENTS.md wholesale. Pin and report actual local commits and installed versions. If local code differs from the inspected GitHub commits in document 07, the local state is the implementation authority; record the difference and adapt the design without silently discarding local work. Reference repos remain read-only. Do not make changes to `qec-decoder-sim` or the catalog to shortcut compatibility; report any actual upstream deficiency and propose a follow-up.

## 2. Persistent coordination files

Store the reviewed handoff under `docs/research/open_window_reproduction/` or an existing equivalent versioned documentation location. Maintain one coordinator-owned `STATUS.md` or `docs/research/open_window_reproduction/STATUS.md` with milestones and concrete test/run evidence, one `EXPERIMENTS.md` (append-only scientific log), and one `DECISIONS.md` (API and scientific deviations). Do not make multiple agents edit those shared files at once. Agents write separate reports under `docs/research/open_window_reproduction/workpackages/` and send summaries to coordinator for integration. Each report must identify changed paths, commit/working-tree diff, commands, tests, output locations, limitations and decisions. Store large artifacts in gitignored `runs/`, `resources/` or a user-selected external location. Do not commit datasets, checkpoints or logs with private paths/secrets. Retain concise manifests and configs in the repository.

At each checkpoint, update the status with completed and pending items, blockers, exact resume command, and the associated run/checkpoint identity. A new Codex conversation should be able to resume from the repository, not depend on the old chat. Avoid background processes with no owner, infinite retry loops, or a job that silently continues after the coordinator loses its state. Use existing runner resume mechanisms and atomic outputs. Prefer short, inspectable jobs for validation and a single scheduler for longer experiments. Before final delivery, terminate only jobs started by this task or leave an explicit receipt if the owner has authorized ongoing local jobs.

## 3. Work packages, dependencies and ownership

The names below define responsibilities, not fixed subagent identifiers. The coordinator may combine packages if actual tooling is limited. No simultaneous edits to the same module or schema without a merge owner. Read-only exploration can start in parallel.

| WP | Owner role | Prerequisites | Deliverables / code ownership |
|---|---|---|---|
| WP0 | Coordinator / interface architect | none | Local environment and Git inventory; scientific contract; existing test baseline; actual source map; write ownership; minimal config and adapter API contract. Amend AGENTS scope and create local branches. |
| WP1 | Reproduction investigator | original archive | Read-only archive inspection, checksums, legacy environment compatibility; run frozen evidence replay in scratch; produce golden fixtures and replay receipt, including selected row schema and exact historical circuit. Own archive importer tests and fixtures; no edits to core schema without coordinator. |
| WP2 | Catalog and observation agent | WP0 API contract; WP1 endpoint details | Catalog source provider, preparation/lock integration, terminal protocol receipt, detector-record dependency and visibility maps, raw DEM provenance; surface equivalence tests and color/BB circuit smoke. Own circuit/observation/provider modules. |
| WP3 | Gap and decoder agent | WP0 interfaces; WP2 prepared-model contract | Generic root/virtual closure/forced constraints, anchored and reselecting semantics, Wills reference adapter, archived MWPM virtual gap and Caliper compatibility. Own scoring/decoder adapter modules and exact oracle tests. |
| WP4 | Neural model agent | WP0 model contract; WP1 checkpoint details | Port four legacy architectures/checkpoint loaders to sibling decoder repo, compatible input encoder, inference parity, train/update/resume tests. Own new neural package modules and tests. Preserve original released Cascade implementations. |
| WP5 | Dataset/training/evaluation agent | WP0 contracts; WP1 selected record map; WP2/WP3/WP4 APIs | Common target registry, legacy weighted data reader, feature cache, training orchestration, paired evaluation/calibration, stats/diagnose, existing CLI extension. Own runner/training/analysis modules. Keep data contract compatible with future adapter. |
| WP6 | Integrator / experiment runner | WP1-5 validated | End-to-end configs, smoke execution, archived parity, bounded local retrain, paired surface results and real color/BB forced-gap smoke; write receipts and runtime profile. Coordinator owns shared config/CLI wiring and integration merge. |
| WP7 | Independent scientific reviewer | WP6 results | Read code and receipts independently; audit hidden leakage, physical endpoint, DEM projection, candidate parity, label and selection comparability, statistical estimates, solver-call counts, legacy test regression and resource compliance. Report actionable issues, retest corrections. |
| WP8 | Future integration reviewer | WP2/3/5 stable contract | Read-only analysis of `qec-decoder-sim` public inputs/prepared-view/decoder/result contracts, identify minimal future extension points and produce migration note + synthetic mapping example, not a new integration implementation. |

WP1, read-only portions of WP2/WP3/WP4/WP5/WP8 can investigate in parallel immediately. Coordinator freezes minimum interfaces before parallel coding. WP2 and WP4 can implement concurrently; WP3 can begin with tiny independent matrices while WP2 builds the real provider. WP5 can build weighted evaluation from saved rows and use fake scorers only for unit tests until actual scorers are ready. WP6 serializes hardware-heavy jobs. WP7 must review the integrated code, not just agent summaries. Prefer small test fixtures over duplicate full experiments. Each agent reports actual code-level evidence and failures, not agreement with a design document.

## 4. Execution milestones and gates

### M0: Preflight and reference inventory

Inspect `git status --short`, `git rev-parse HEAD`, `git branch --show-current`, Python/Conda versions, available disk/RAM/cgroup limit/CPU/GPU; inspect package imports and local AGENTS. Locate the original archive and verify hashes. Check current simulator and decoder tests using their own instructions, retaining output. Resolve catalog package and recipe schemas, inspect pinned forced-gap source. Inventory old and new APIs, identify data/schema and checkpoint version differences. Do not run Gurobi/CPLEX opt-in tests or install incompatible native dependencies as part of this baseline. M0 passes with a concrete execution plan, source identities, actual environment receipts and test results (including preexisting failures).

### M1: Archived reference replay

Run the original implementation against the provided selected datasets/checkpoints and archived numerical anchors (document 04). Reproduce the fixed policy evaluation independently from selected rows. Source replay/label checks where data and version allow; determine exact availability of hidden diagnostic records and model inputs. Freeze golden fixtures (small subset per L) and archived comparisons, and classify any discrepancy. No new model experiments until the archive has been understood. If full replay cannot run in local environment, demonstrate what can be independently reproduced from saved rows and explain the exact missing capability; do not declare parity by reading CSV alone.

### M2: Catalog-backed preparation and shared-target layer

Implement catalog adapter; export original locks and validated derived circuits. Assert equivalence with legacy d11 generator at all historical L. Demonstrate deterministic sample identity independent of scorer order, correct visibility cut, native observables and label separation. Run tiny surface tests and physical fresh smoke. Existing native-observable and released Cascade reproduction configs still pass. New target types and prepared observation contracts are typed and documented. Test record parity, zero-support mechanisms, versioned transforms, invalid recipe rejection, offline lock replay, and no hidden-label access. Gate requires actual materialized catalog circuits, not a mock provider.

### M3: Generic forced-gap scoring

Implement and test both anchored and reselecting gap with exact tiny oracle, explicit validity and nonconvergence. Implement legacy virtual matching adapter with 3-call contract and Caliper reference with <=30 online-call contract. Validate on d3 and archived d11 fixtures. Perform real BP-LSD and/or Relay candidate tests and demonstrate constraints on color and BB where supported. Distinguish a forced logical class from a reselected result; never silently replace fixed target labels. Gate requires parity-valid candidate and original-weight checks and actual call counters, not merely successful return values. Report unsupported combinations rather than claiming universal solver support.

### M4: Model and evaluation integration

Port frozen model checkpoints and compare tensors/logits/risk against legacy source; complete the full archived scorer/evaluation parity across six L. Integrate one config-driven training path and run a real optimizer update and resume for each implemented model recipe. Reuse selected joint training features if complete; execute a bounded retrain and compare validation metrics. Verify weights, calibration, exact physical counts, policy freezes, ties and paired analysis. No new model architectures or test-selected checkpoint. Gate requires ability to add/register a new scorer without resampling/relabeling or changing the analysis engine. Preserve released Cascade APIs/checkpoint behavior.

### M5: Fresh local experiments and cross-family checks

Follow document 05. First d3 then d11 short-window fresh smoke with catalog. Run a valid closed-gap/virtual-gap pair and Joint scorer on identical fixed-label data; include other supported scores. Measure wall times and resource limits, report absolute accepted counts. Run real color and BB72 catalog endpoint, paired labels and supported forced gap. If one backend unavailable, try another supported free/local backend; do not require unavailable commercial licenses. Record whether native decoder packages actually ran. Extend shot count only after pilot; any insufficient precision is explicitly quantified. Reproduce archive statistical claims without promising new dominance; report precise limitations. Optional historical adaptive replay only after M5.

### M6: Independent review, documentation and handoff

WP7 reviews and reruns critical tests. Coordinator fixes high-severity issues and reruns regression/smoke. Write future qec-decoder-sim integration note (WP8), update README/config examples, install instructions, architecture and AGENTS scope. Verify local repo status and exact branch/commit(s); no remote changes. Record all artifacts, test results, failure/skip reasons, runtime and resource usage, and commands for resumption or longer experiment. Mark each gate `passed`, `partial` or `blocked` with evidence, not an optimistic binary. Final result is a working baseline/reproduction platform, not a paper-scale scientific conclusion.

## 5. Suggested first local commands (adapt to actual checkouts)

Do not assume paths or create duplicate clones blindly. From the confirmed simulator root, discover adjacent repos, inspect their AGENTS.md and manifests. Existing documented setup in prior checked repo:

```bash
# only if environment requires setup; choose cpu or cuda based on actual GPU
bash scripts/bootstrap.sh cpu
bash scripts/prepare_resources.sh
conda activate cascade_postselection
python -m pytest -q
(cd ../cascade-decoder && python -m pytest -q)
```

Install the catalog package in this environment using its documented project setup, e.g. `python -m pip install -e /verified/path/qec-benchmark-catalog` after inspecting its dependencies. Check actual version and recipe resolution. Do not install every dependency extra or use public network unnecessarily. Respect WSL storage performance; keep active work on Linux filesystem rather than slow Windows-mounted scratch if feasible. Do not request broad unrestricted filesystem/network permissions; use workspace/sibling permissions already granted by owner, request only the specific access needed. If sibling write access is not available in the app, coordinator can complete read-only inventory and simulator-only work, but must report the blocker to decoder porting rather than claiming completion.

## 6. Required final report

Produce a concise `IMPLEMENTATION_REPORT.md` containing: (i) branch/local commits and exact code changes; (ii) source and dependency identities including catalog locks and archive digest; (iii) test suite and gate table with commands, counts and logs; (iv) historical replay table including archived vs reproduced counts, scores, differences and reasons; (v) fresh surface/color/BB results and unsupported cases; (vi) computational budget, wall times and saved artifacts; (vii) remaining integration issues and reproducible follow-up commands. The owner should be able to inspect the exact outputs in WSL. Preserve a deterministic baseline that later agents can improve on a fresh validation set. Do not change the definition of success after seeing results.
