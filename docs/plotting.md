# Publication figures

The analysis command writes the existing numerical report and uses rsmf to render
vector PDF and 300 dpi PNG files. PNGs are rasterized from the PDFs. Default sizing
uses the 10 pt, two-column REVTeX 4.2 formatter. Post-selection and a small physical
sweep use a single column. A reliability grid with multiple observables or an LER
plot with more than three series uses a wide figure by default. The renderer uses
an isolated headless Matplotlib PGF process.

## Set up and render

Install the Python dependencies with the simulator bootstrap. For publication
figures, provide pdflatex, TikZ/PGF, Latin Modern, stmaryrd, amsmath, and a PDF
rasterizer. The default figures use pdftocairo when available and Ghostscript
otherwise. On Debian or Ubuntu these are supplied by texlive-latex-base,
texlive-latex-extra, texlive-publishers, texlive-pictures, texlive-science, lmodern, and poppler-utils.
Install the manuscript's LaTeX class and any packages referenced in the custom
preamble. The default sizing declaration uses revtex4-2.

```bash
bash scripts/bootstrap.sh cpu
bash scripts/check_plotting.sh
bash scripts/analyze.sh runs/smoke_plotting_50k --plot-config configs/publication_plot.yaml
bash scripts/plot_sweep.sh configs/physical_error_plot.yaml
```

The check renders an explicitly synthetic PDF/PNG pair in `runs/plotting_check/`.
For analysis on a compute node without TeX, pass `--no-plots`. Later, run
`cascade-postselection plot RUN_DIRECTORY --plot-config configs/publication_plot.yaml`
in the Conda environment to use the existing `analysis.json`. The physical sweep reads
saved `config.yaml` and `run.json` directly. Optional selected curves also read saved
`analysis.json`. Generate the requested threshold or acceptance grid in analysis first.
Plotting leaves the simulation configuration and committed shards untouched.

## Style and labels

`configs/publication_plot.yaml` shows the independent `style` schema. Paths in YAML
resolve relative to the YAML. Use a `document_class` declaration supported by rsmf,
or specify `manuscript: paper.tex` for rsmf to obtain document dimensions and font
sizes from its preamble. Supply any extra LaTeX packages, font declarations, or
macros needed for figures in `style.preamble`. Plotting applies those additions
after the built-in serif and mathematical packages.

`wide` selects full manuscript width in two-column mode. `width_ratio` is a fraction
of the selected width, and `aspect_ratio` is height divided by width. Available
per-figure overrides are `style.figures.postselection`, `style.figures.reliability`,
and `style.figures.physical_error`. Each can override the sizing fields and
`axes.x` or `axes.y`. Set `style.dpi` to at least 300. `style.labels` accepts
decoder, view, code, and score labels, including `cascade`, `mwpm`,
`constrained_gap`, `closed`, `open`, `bb72`, `surface`, `min_abs_logit`, and
`mwpm_gap_abs`. Ordinary strings are escaped. Use a mapping such as
`{latex: '$\min_j|\ell_j|$'}` for intentional TeX.

Use the vector PDF at its natural size in the manuscript. A full-width figure
uses `figure*` in a two-column document.

```latex
\begin{figure}
  \centering
  \includegraphics{figures/postselection.pdf}
  \caption{Accepted block error rate across realized abort rates.}
\end{figure}
```

## Measurements

The horizontal coordinate for post-selection is `1 - acceptance` using the
realized retained fraction after ties, per attempted memory experiment. The
vertical coordinate is the conditional block error fraction among accepted shots.
Threshold and acceptance-grid rows are sorted by abort rate with repeated
accepted sets drawn once. Empty accepted sets remain undefined in the report.

The horizontal coordinate for physical-error sweeps is `circuit.p`. The plotted
per-logical-qubit, per-round comparison applies Cascade Eq. (1) to the raw block
estimate and each confidence endpoint. It uses the native observable count and
configured syndrome rounds under independent-logical and independent-cycle
assumptions. Undefined conversions are null in `physical_error.json` alongside
raw counts and rates. A log axis omits nonpositive physical rates. The sweep
groups matching code, basis, provider, noise, target, checkpoint, observation
window, round count, uncertainty level, and selection rule. Repeated physical
rates in a compatible series are rejected. External Stim files are shown as individual points.
`selections: [{}]` plots all shots.
Optional `{score: min_abs_logit, threshold: 3.0}` or
`{score: min_abs_logit, acceptance: 0.95}` uses the existing row with that rule.
The journal-style axis and legend treatment was guided by Figures 2 and 5.
[Cascade paper](https://arxiv.org/html/2604.08358v1)

Both LER figures use the configured Clopper–Pearson intervals. Open downward
triangles mark the upper endpoint for zero failures, with a break in the
measured curve. Reliability is shown per native observable on linear axes using
the model-implied bit probabilities and the original bin counts and intervals.

## Run the 50,000-attempt smoke test

```bash
bash scripts/prepare_resources.sh
bash scripts/smoke_plotting_50k.sh
```

The wrapper runs or resumes the released C6p BB72 CPU experiment from
`configs/smoke_plotting_50k.yaml` and renders from the saved analysis. Both frozen views decode the same
50,000 attempts. Outputs are in
`runs/smoke_plotting_50k/`, including `postselection`, `reliability`, and
`physical_error` PDF/PNG pairs. The smoke verifier checks the committed ranges
against deterministic Stim replay, then checks paired predictions and scores,
post-selection counts, and figure exports.
