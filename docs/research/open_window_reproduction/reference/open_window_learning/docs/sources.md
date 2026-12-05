# Source audit and architecture provenance

Audit date: 2026-12-04. Sources were read directly; repository and checkpoint
identities below are distinguished from the new implementation in this package.

## Cascade

Gu, Bonilla Ataides, Lukin and Yelin, *Scalable Neural Decoders for Practical
Fault-Tolerant Quantum Computation*, arXiv:2604.08358v1 (2026-04-09).

- [Paper and Methods](https://arxiv.org/html/2604.08358v1)
- [Author project page](https://andigu.github.io/projects/cascade/)

Methods describes a learned embedding, preactivation bottleneck residual blocks
of width H with an H/4 convolution, batch normalization and SiLU, check-to-data
scatter, logical-support average pooling, and an H→2H→1 readout. Surface codes
use 3×3×3 convolutions. BB convolutions factor into check→data→check.
Training uses Stim memory experiments, R=d, averaged binary cross-entropy,
a short low-noise curriculum, Muon/Lion and EMA weights. Target circuit noise
is p=0.007 for surface codes and 0.0055 for BB codes. Reported convergence uses
approximately 3e8 examples. Data availability says data are available on request.

The author website provides model16.onnx and model64.onnx for its interactive
d=15 spatial-syndrome demonstration. The accompanying script has input shape
[1,16,16]; these are not the repeated-measurement checkpoint used here. No
author-provided circuit-memory training checkpoint was obtained in this audit.

## Rapids

Jin, Yelin and Gu, *Scaling classical hardware for accurate real-time quantum
error correction*, arXiv:2611.26447v1 (2026-11-19).

- [Paper, Fig. 2, Methods and Extended Data](https://arxiv.org/html/2611.26447v1)
- [Hardware archive DOI](https://doi.org/10.5281/zenodo.24360244)

Rapids replaces whole-experiment readout with per-round spatial pooling and a
GRU. B surface convolution blocks give a 2B+1-round receptive field, including
B future rounds. Zero padding is applied beyond the final transversal readout.
FPGA changes include depthwise convolution, Monarch channel mixing, 8/4-bit
quantization-aware training and leaky ReLU. Training uses final-logit BCE on
Z-memory experiments of length R=3d; surface/color noise is SI1000. These tests
do not hide destructive-readout detectors at an intermediate cutoff. The archive
is described as FPGA designs, a generator and routed hardware checkpoints; this
environment received HTTP403/timeouts, so its training-code contents were not
verified. Finite-window experiments here use no Rapids checkpoint or FPGA code.

## Previously used BB72 C6p checkpoint

The restored user audit package `cascade_bb72_audit_2026-12-02.zip` identifies
C6p as the CoDecoder reimplementation, H=512, B=6, 12,335,617 parameters,
`res='skip'`. It is not an original-author Cascade checkpoint.

- [CoDecoder pinned revision](https://github.com/a85tract/CoDecoder/tree/542c45dd675e7c17197424398b24913179ced71f)
- [Cascade comparison notes](https://github.com/a85tract/CoDecoder/blob/542c45dd675e7c17197424398b24913179ced71f/cascade/bb72/CASCADE.md)
- [Network implementation](https://github.com/a85tract/CoDecoder/blob/542c45dd675e7c17197424398b24913179ced71f/training/bb/ising_compare/bb/cascade_net.py)
- [User adapter pinned revision](https://github.com/AKTKN/cascade-decoder/tree/33e1c1750fc63562e0b51884f19f1e63f4f7fc40)

CoDecoder's network source explicitly describes its implementation choices,
including temporal offsets and both residual-scaling conventions. Its release
notes say inference copies of checkpoints are provided and the training program
is not released. The repository license is Apache-2.0. We read these files for
provenance; no CoDecoder source or checkpoint is copied into the new model.

The restored C6p audit changed 36 terminal detector tokens to the learned ABSENT
embedding. It retained all seven time slices in pooling and frozen BN statistics.
That diagnostic was not an open-trained model. Its BB72 raw-observable labels
also differ from the fixed-recovery failure labels used in the new experiments.

## Implemented finite-window network

`src/openwindow/model.py` is a new **Cascade-inspired** implementation. Default
settings are H=32, B=3, ordinary PyTorch initializers and FP32 execution. All
spatial operators use a fixed surface-code grid. This is a scaled architecture
study, not reproduction of the papers' trained performance.

| Component | Present implementation |
|---|---|
| Input | [N,T,Y,X], seven learned tokens distinguishing check type, observed bit, absent site and unobserved terminal check |
| Backbone | Three H→H/4→H bottlenecks; preactivation BN+SiLU; 3×3×3 convolution |
| Residual | Default x+f(x)/sqrt(2B); optional x/sqrt(2B)+f(x) reproduces CoDecoder's `skip` convention |
| Scatter | Width-H convolution with kernel (1,2,2), check grid (d+1)² to data grid d² |
| Logical pool | Mean on a supplied logical-support mask and observed time slices |
| Boundary pool | Optional concatenation of the last observed slice's logical-support features |
| Direct risk head | Two-layer MLP with hidden width 2H; optional online scalar-feature fusion |
| Closed pretraining head | Separate MLP using all time slices, predicting the raw observable |
| Hidden auxiliary head | Terminal spatial 1×1×1 logits; true hidden bits appear only as training targets |
| Joint head | Small-code alternative P(h,F\|v); F marginal gives risk, without an argmax-h plug-in |

For d=3 and four hidden bits, the joint head has 16×2 outputs. Its exponential
size is capped explicitly at 12 hidden bits; it is not the proposed scalable
implementation for BB72. The direct risk head scales independently of the number
of hidden sectors. Hidden marginals are auxiliary predictions, not an assertion
that the hidden bits are independent.

With default boundary pooling and no scalar features, the direct model has
19,875 parameters and the joint model 21,890. Head initialization copies the
closed readout into the direct head, or distributes it equally across hidden
sectors in the joint head. Fine-tuning must then update the complete network
because the label and observation conditions have changed.

No GRU, Monarch operation, quantization-aware training or custom GPU kernel is
needed for this fixed-window experiment. A GRU becomes an architectural option
when a persistent state across variable-length windows is itself being studied.

## Training-target interpretation

For a fixed continuation and recovery R, the direct target is

\[
q_R(v)=P(F_R=1\mid V=v).
\]

Binary cross-entropy with actual failure labels has population minimizer q_R.
When exact small-code probabilities are available, the same statement holds
with soft targets and their physical observation probabilities. The joint target
is P(h,F_R\|v), and summing its F=1 entries gives the same risk. A separately
predicted most-likely hidden pattern is therefore not required for the risk
definition. Observed-syndrome-derived virtual gaps may be online features;
true closed gaps and actual hidden syndromes may only be teacher targets.

Closed pretraining is an ablation of transfer initialization. Training the
new open risk objective from scratch is also necessary to assess whether that
initialization helps under a fixed training budget. Neither model selection nor
calibration may use the held-out evaluation shots.
