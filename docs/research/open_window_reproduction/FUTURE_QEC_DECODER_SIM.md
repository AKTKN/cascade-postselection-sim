# Future qec-decoder-sim integration

Reference main revision `2cd4c672c0aef7a5bfde666969e120e1e7254891`. The current
implementation runs in Cascade Postselection Simulator.

Use `prepare_source` for the verified catalog circuit and keep the original lock
alongside any consumer diagnostic transformation. Construct the strict raw DEM
on the derived circuit. A prepared observation needs the full detector IDs,
observable order, measurement cutoff, and ordered visible and hidden ID maps.
A source resolved from a DEM-only recipe lacks the measurement information
needed for causal visibility.

Use `prepare_view` and `DemMatrixSpec` for declared candidate inference
matrices. Root and forced solves must share original mechanism columns and
priors. Merging projected rows by syndrome alone can destroy hidden or logical
signatures. Keep the sampler independent from decoder-specific decomposition.
The common decoder output provides predictions and correction weight.
Virtual completion also needs a valid original-column correction or an
equivalent verified hidden-parity result. Add an optional capability returning
a correction and checked re-constrained solves. It should report convergence,
cost, and proof of infeasibility only when the backend can establish it.

For example, full detector IDs [0, 1, 2] with visible IDs [0, 2] yield
online input [D0, D2]. Close on the virtual D1 obtained from the root
correction. The evaluator alone uses the actual D1 and the native observable
vector to form the residual and fixed block failure. Anchor and reselected
predictions remain score diagnostics. The existing native-observable path
keeps its own outcome semantics.

A score declaration needs input view, direction, units, candidate decoder
identity, fixed target identity, and typed validity and resource counters.
Persist paired score shards by global shot IDs referencing a reusable physical
dataset. Validation freezes thresholds and tie policy against one target.
Evaluation consumes an independent compatible test cohort.
