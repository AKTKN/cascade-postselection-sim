# Integration decisions

- Catalog v0.0.1 uses `memory_basis`. The historical surface endpoint removes
  exactly the terminal Stim X_ERROR and retains the catalog lock unmodified.
- The open cutoff for Clorco d5 is before the coalesced 28-qubit Z
  measurement instruction. Nine X-basis measurements follow it. All
  detectors depending on records at or after that cutoff are hidden.
- PyMatching supplies the historical surface labels. The exact surface gap
  uses the archive's separate graph model with logical parity as a node.
- For matrix decodes the verified visible root anchors its virtual sector.
  Reusing the root saves one solve. A finite heuristic gap can be partial.
  The forced-leg validity is stored in native logical order.
- A practical BB72 run uses BP-OSD after the BP-LSD and Relay attempts exceeded
  the local pilot time. Both the scorer and fixed decoder use BP-OSD under
  that point's target manifest.
- Case-control training uses fixed historical train and validation split
  identities. The joint mismatch head consumes an offline, shot-ID-checked
  sidecar for training only.
- Fresh finite sample policies use hash-based randomized ties. Historical
  replay retains the archived fractional-tie procedure and paired bootstrap.
