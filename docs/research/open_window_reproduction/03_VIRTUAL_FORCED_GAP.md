# Virtual closed boundary and forced-gap baselines

## 1. Required algorithm

Use the Wills/Yoder/Chuang forced-gap idea (arXiv:2605.20346) and the owner's `decoder-confidence` implementation as references, distinguishing the exact minimum-weight quantity from heuristic candidate search. The generic virtual-boundary baseline must work with decoder-specific inference models for surface, color and BB codes whenever the required capabilities exist. It must not require a 2D matching graph in its definition.

Let A=[A_v; A_h] be the full detector matrix of the selected inference model, B the observable matrix with k rows, p the physical/effective independent mechanism priors and w_j=log((1-p_j)/p_j). All candidate weights below use the same original w and the same physical variable space. Hidden syndrome is a row constraint, not an extra independent random bit with an arbitrary prior. The fixed-target closed decoder may use another explicitly identified model, but gap comparisons cannot compare weights across models.

Step A (virtual completion): decode the observed syndrome v on A_v with no constraints on A_h. Obtain a **valid physical candidate** e0 satisfying A_v e0=v and compute h0=A_h e0, ell0=B e0, w0=w^T e0. For a heuristic decoder e0 need not be optimal. A prediction of only ell0 is insufficient to obtain h0. Alternatively use a proven equivalent method that returns hidden parities, such as the archived surface matching construction treating hidden outputs as tracked logical-like labels; verify against exact tiny problems. Do not infer h0 by zero filling, using true H, or independently decoding each hidden detector. Avoid merging projected columns with different hidden/observable signatures; if the root decoder merges them, recover a valid full-model candidate with a documented exact or approximate lifting rule and verify its parity and cost. A zero-visible-support mechanism that can flip H or O must not disappear from the inference representation. If a graph decoder cannot represent a relevant column exactly, report its declared approximation or unsupported capability; sample physical truth from the raw model nevertheless.

Step B (virtual closure): construct s0=(v,h0) in native full-row order. Decode under A e=s0. For an exact root solve, e0 is already a global minimum in the chosen sector, so the baseline class cost equals w0; for heuristic roots optionally re-decode with full constraints, log both candidates/costs and verify parity. Distinguish the historical root/class-solve path (three MWPM calls for k=1) from a general root + full baseline + forced calls implementation. Never silently assume the full decode returns the same class. Define and store the anchored class before forcing.

Step C (forced class search): for each i=1..k, append the constraint

\[
B_i e=1\oplus \ell_{base,i},\qquad
\begin{pmatrix} A\\B_i\end{pmatrix}e=\begin{pmatrix}s_0\\1\oplus\ell_{base,i}\end{pmatrix}.
\]

Run the configured constrained decoder, check returned physical candidate against BOTH detector and logical constraints, recover B e and compute original physical weight. For each distinct logical class retain its lightest valid candidate. For exact class-constrained solves and fixed base class, the union over i covers every class different from the base; hence `min_i W_forced_i` is the exact minimum competing-class weight. There is no need to enumerate 2^k classes for this gap, but the solver itself can be difficult. In general BP/Relay etc. return heuristic candidates. Track the number of calls, convergence, iteration counts, fallback, constraints and actual costs. With k=12, one baseline + k forced calls is 13 per fixed sector; virtual completion adds a root solve unless a valid candidate is reused. A baseline-plus-k limit is not a universal wall-time guarantee.

## 2. Anchored and reselecting gap semantics

Implement explicit named variants; never mix their prediction or score contracts:

- `anchored_forced_gap`: G_anchor=min_i C(e_i)-C(e_base), with all e_i forced relative to the original base. Keep base prediction. A heuristic negative signed gap is meaningful evidence that a competing candidate beats the anchor; do not replace by absolute value or silently reselect. For k=1 and exact class weights, an anchored signed comparison to the selected class is straightforward. If the scorer is evaluated on fixed F_D, do not update F_D if a competing solution is found. If the fixed downstream target class is different from the gap baseline class, declare it as a baseline-confidence feature, not an exact likelihood of F_D.
- `reselecting_forced_gap`: pool baseline and forced solutions, minimize weight within each distinct logical vector; select best vector and subtract its weight from the best different vector's weight. Gap is nonnegative when a competitor exists. Return the reselected hard decision separately. This matches the candidate-pool structure of Wills-type methods and `forced_gap_ml`; with heuristic candidate search it need not equal exact class gap.
- `wills_reproduce`: separate Relay-specific paper-aligned profile, not a synonym for all forced gaps. Read actual paper and pinned repo source. Reference `_wills_reproduce.py` uses separate baseline/forced Relay adapters with differing `num_sets`, naive appended row (no random split), pools lowest-weight distinct logical classes and reselects. It defines a failed baseline as erasure with gap 0 counted as error, and a successful baseline with no converged forced run as +inf by convention. Repository implementation documents a simplification: only best-of-legs candidate per Relay invocation rather than all converged legs as in the paper. Preserve these semantics only under explicitly named compatibility profile; don't describe it as a full paper reproduction until candidate collection and source conditions match. Do not silently override a failed constraint as `+inf` in the general score.

If no valid forced competitor is found, store `no_valid_competitor` with count/status. Distinguish proven infeasibility from search nonconvergence. Generic policy must be explicit, e.g. invalid scores rejected or ranked conservatively, with actual coverage reported. For historical Wills profile keep the exact documented conventions and record rates. For native-observable joint decoding, reselected prediction may change failure; for fixed-D target, all scores are compared on the same precomputed labels. Store both as separate evaluations.

## 3. Closed and open baseline matrix

Implement `closed_gap` using actual H (evaluation/oracle baseline only). Implement `virtual_gap` via h0 from visible-only completion followed by the same forced-gap procedure; return root cost, h0, ell0, anchored/reselected gap, validity and call counts. Reproduce archive `VirtualPrior` exactly for d=11: one open matching producing h0 and root logical parity plus two fixed-h0 logical-class solves, `abs(W1-W0)` as historical score; root forced cost checked against root cost. It is a one-bit exact matching-model special case. Do not accidentally replace it with an open logical gap `min_ell W_ell(v)` with H still unconstrained. Keep existing `open_naive_mwpm_gap` as a distinct baseline if useful. Actual H is used only in closed evaluation, teacher labels and offline mismatch diagnostics. Implement M=1[H != h0] offline and store h0 as packed vector (not an integer capped at 64 bits) to accommodate BB and larger codes. Baseline cache key includes complete inference model ID, visibility mapping, decoder params, seed and anchored/reselected convention.

Port the archived budgeted Caliper B18/b6/M30 matching-update implementation as a surface-compatible baseline, retaining historical call cap and assumptions. It is not the published authors' implementation; scope results to the reference variant. Do not implement general Caliper by assuming a matchable graph for color/BB. For unsupported cases state capability reason. Historical M32 audit is not final comparison. Add a tiny-code brute-force oracle enumerating hidden sectors and logical classes to validate exact min-sum and marginal probabilities. It is an offline test, not a scalable production baseline. For tiny independent Bernoulli models use exact DP/XOR convolution or enumeration including degeneracy; compare against hand-constructed cases.

## 4. Decoder adapters and capability policy

Study `decoder-confidence` at pinned commit 92e71aecb8fad3cea5c6d909876a95069e99201f, especially:

- `src/decoder_confidence/decoding/_decoder_adapter.py`: decoder adapters, matrices/weights, rebuild semantics;
- `_constraints.py`: append row and optional random split with auxiliary priors 0.5, `build_constrained_system`;
- `_forced_gap.py`: `ForcedGapMLDecoder`, reselecting candidate pooling and configurable split/nonconvergence;
- `_wills_reproduce.py`: `WillsReproduceDecoder` and separate Relay settings;
- `_linearize_logicalgap.py`, `_ilp_logicalgap.py`, `_ilp_cplex_logicalgap.py`, `decoder_factory.py`, and tests;
- `AGENTS.md`, `ARCHITECTURE.md`, `FUTURE.md`, `documents/relay_bp_nonconvergence_behavior.md` for limitations and test safety.

Do not copy a wrapper blindly: verify exact variable correspondence and returned parity, especially projected columns with same visible support. Reference repo has known gaps (no MWPM/VIBE tests in its documented status, Relay mock-only coverage in parts, solver/licensing issues). Its generic `_forced_gap.py` and Wills reproduction are reselecting; an anchored variant is explicitly separate. Random split must be optional, deterministic, and preserve the original parity constraint after eliminating auxiliary variables; exclude auxiliary columns from physical cost and B e. Do not split an observable row by a rule that changes the feasible set. Freeze per-decoder options and seed; do not mutate shared decoder instances concurrently.

Prioritize:

| Decoder | Expected initial use and validation |
|---|---|
| PyMatching MWPM | Surface; use archived class-constrained graph solver or a parity-constrained exact path validated on tiny graphs. Appending arbitrary observable rows to matching matrices can create hyperedges, so do not claim generic matrix augmentation is valid for MWPM. Verify graph decomposition/parallel-edge merges and hidden root parity. |
| BP-LSD | Generic matrix A_v root and appended logical constraint; validate original physical columns after augmentation. First color and BB smoke candidate. |
| Relay-BP | Generic matrix root and forced constraint, explicit convergence, deterministic settings, candidate reconstruction. Check installed version/API vs reference; avoid rebuilding native modules unnecessarily. No fake passing smoke with a mocked decoder. |
| ILP or exact enumerator | Tiny oracle. Use available open solver or enumeration; optional licensed Gurobi/CPLEX only with owner-approved setup. Never opt into shared license calls by default. |
| Chromobius / concatenated MWPM / Tesseract / others | Register capabilities if installed and compatible. A logical-bit-only backend does not automatically support hidden completion or arbitrary forced solves. Use as fixed D or native closed scorer where appropriate. Do not claim unsupported forced-gap capability by replacing the algorithm without naming it. |

Use source-appropriate decoder matrix construction. For BP family retain hyperedges and logical-only mechanisms; for graphlike model record decomposition and disjoint-error approximation explicitly. Keep identical weight definition for root/baseline/forced within each variant; log any clipping of priors. Do not equate a decoder's returned objective with physical log odds without verification. Separate ordinary decoder failures and forced search failures. Full DEM source sampling is independent of all these choices.

## 5. Tests and acceptance criteria

1. Exact hand-constructed models: projection with distinct H/O signatures, visible-zero logical-only event, k>1, tied costs, negative anchored gap from approximate candidates, no competitor, malformed/invalid candidate, high-weight logical row, >64 hidden bits, observable order, and split constraint equivalence. Compare min-i result to exhaustive full-class enumeration on tiny feasible models.
2. Surface d=3: compare legacy root h0, costs, class gaps and closed gaps across all feasible visible syndromes where tractable; verify exact projected DEM distribution independently. d=11 replay selected records from archive; numerical agreement within documented solver tolerance; tie-dependent alternative h0 must be identified and its effect checked, not ignored.
3. Real BP-LSD and/or Relay-BP color/BB smoke: verify every valid candidate parity, convergence status, weight and paired shot IDs. Compare heuristic gap against tiny exact oracle when feasible. Record unsupported combinations and native package errors; do not substitute mock results for real runs.
4. Leakage test: arbitrarily change H/O and evaluator labels without changing V, static metadata or RNG; open scores and h0 must be identical. If only a subset of full detectors is given, reject accidental full-width inputs to the open interface. Check both normal path and feature-cache read path.
5. Save score, status, cost, actual number of solver calls, and reference candidate provenance. Make the historical 3-call and Caliper <=30-call budgets testable; count closed label separately. Runtime reports distinguish preparation, compilation, data transfer, feature extraction, solver, neural inference and analysis.
