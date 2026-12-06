# Surface-code window LER with zero buffer

Each attempt executes exactly L noisy extraction rounds of the rotated surface-code Z memory at p = 0.005, followed immediately by an ideal transversal Z measurement. Visible detectors use only records available before that measurement. The physical observable O is its native logical Z parity. Both experiments simulate new physical circuits, retain the native observable for evaluation and use the same shots for all estimators at a point. The earlier campaign used a different terminal noise model and scored full-decoder failure.

The [independent gap audit](../virtual_gap_audit/README.md) revisits the original shots, compares fixed hidden parities with fixed temporal-boundary edges, and checks the sliding-window control from Mishima et al.

## Which endpoint defines a window?

The previous circuit removed only the data readout X_ERROR. The independent fault mechanisms in the original exact, undecomposed DEM which flip O and produce no visible syndrome give odd-parity probabilities of 1.93355%, 2.28569% and 2.63524% for d = 11, 13 and 15. The values are independent of L within each distance. A decoder given the ideal readout checks can see the effects of those faults.

**Visible-syndrome-preserving projection.** Within the last extraction only, propagate the sensitivities of all visible detectors back to each circuit noise location. On each qubit, suppress an invisible X or Z component of a Pauli fault; suppress Y if its total local signature cancels. Preserve visible components on other qubits of the same two-qubit fault. Map any net-silent branch to identity. The remaining mutually exclusive alternatives at the gate keep their total assigned probability, with identical alternatives combined. The simulator implements this at the physical channel before sampling. The visible signature of each branch is preserved. This removes every single branch with zero visible signature and nonzero observable flip. It leaves 16, 19 and 22 distinct **nonempty** visible signatures that have single faults of both logical parities, at every tested L for each respective distance.

For d = 11, L = 4, the faults Z3 X25 at tick 24 and Y3 at tick 23 both fire D305 and D306. The former also fires the hidden D425, and the latter flips O. Independent forward injection verifies both outcomes at each distance and length. Even if all other gate noise were revealed, these two alternatives, with the other location idle, give an unconditional visible-only LER lower bound of 0.0003317778 at p = 0.005. Post-selection can discard ambiguous shots. The bound applies at zero abort. [Fault pairs and exact probabilities](single_fault_witnesses.json)

**Registered terminal Z checks.** As a stricter control, also fold each surviving final-round alternative with a nonzero ideal terminal Z-check discrepancy into identity. This changes the visible statistics of some detectable joint faults. It retains noisy extraction gates and introduces no extra round. All nine full detector models have zero mechanisms incident on the hidden Z checks and graphlike distance d. The true terminal hidden syndrome and its incident-edge MWPM estimate are consequently both identically zero. The virtual and complementary gaps coincide for every L, including L = d. This equality follows from the additional noise assumption. It does not establish equal performance for a general noisy terminal extraction.

## Paired evaluation

Each endpoint uses 200,000 shots at each of the nine geometries, for 3.6 million physical attempts altogether. The prefix decoder first minimizes the open matching cost, recording its logical prediction a and hidden syndrome estimate h. Virtual gap fixes h in both class solves and scores the absolute difference of the class costs. The **open class gap** allows h to vary independently in each solve. The closed absolute gap uses the observed terminal syndrome H in both solves. The signed closed comparator for the open prediction is the cost in the opposite class minus the cost in class a using H. It can reject very confident closed predictions which disagree with a.

The primary window outcome is a XOR O. The closed-decoder outcome is the native closed MWPM prediction XOR O. Within each panel all scorers predict the same outcome. The frozen wall_multi model uses only the visible bits and the corrected decoder graph; it uses the archived checkpoint at d = 11 and distance-specific CNNs at d = 13 and 15. Its weights were fitted on the previous endpoint. Historical Caliper scores belong to different circuits and shots. No matching Caliper data were available.

Sampling uses exact Stim circuit channels. The MWPM graph alone uses Stim's disjoint-channel approximation and graphlike decomposition. Physical failures for both decoders are counted on every shot. A bounded uniform sample is then retained within each of the four outcome strata; inverse inclusion weights recover each stratum's population. Curves accept equal-score ties fractionally and interpolate at fixed abort fractions. Bands use 500 paired stratified bootstrap replicates with multinomial physical counts. They are pointwise and shown only with at least 20 retained accepted failures. A zero event count remains a finite-sample observation. The frozen estimator and plotted thresholds were not tuned on these shots.

| Endpoint | d = 11 | d = 15 | All nine numerical curves |
|---|---|---|---|
| Visible signatures preserved | [PDF](d11_abort_ler.pdf) | [PDF](d15_abort_ler.pdf) | [CSV](curves.csv) |
| Registered terminal Z checks | [PDF](registered_z/d11_abort_ler.pdf) | [PDF](registered_z/d15_abort_ler.pdf) | [CSV](registered_z/curves.csv) |

The registered-check figures combine the coincident gap traces. The visible-preserving figures display both outcome definitions. At 20% abort and L = d, the frozen model, virtual gap and open class gap give visible-decoder LERs of 12.06%, 12.59% and 5.23% at d = 11 and 16.87%, 17.48% and 10.68% at d = 15. In the same weak endpoint the signed readout-assisted gap gives 0.0075% and 0.00625% respectively. This comparison gives no evidence of closed-gap parity for the learned model.

In the registered-check control at 20% abort, the d = L = 11 model retained 2 failures and virtual/closed gap retained 6, giving 0.0000125 and 0.0000375. At d = L = 15 both had zero observed accepted failures. The sample is insufficient to establish learned-model superiority. Across all retained control shots the largest absolute difference between the float32 online virtual score and float64 closed gap was 0.00000191. Local execution used at most two point workers and a peak of 688.1 MiB per scoring process. The simulator Conda test suite passed all 37 tests, including the local PBS mock.

## Replay

The [point receipts](points.json) give seeds, physical and matching hashes, exact failure counts, peak per-process resident memory, source revisions, model fingerprints and per-point artifact paths. Stratum order is neither decoder failed, closed alone failed, visible alone failed, both failed. Packed attempts and model scores stay under the indicated local run directories. The fixed inputs are the prepared catalog points and archived weights from the [preceding campaign](../../../research/surface_window/README.md). Execute from the simulator checkout with that campaign available.

```bash
source research/surface_window/env.sh
for i in {0..8}; do
    python research/surface_window/buffer0_data.py "$i"
    python research/surface_window/buffer0_score.py "$i"
    python research/surface_window/buffer0_data.py "$i" --registered-z
    python research/surface_window/buffer0_score.py "$i" --registered-z
done
python research/surface_window/buffer0_witness.py
python research/surface_window/buffer0_receipts.py
python research/surface_window/buffer0_figures.py
```
