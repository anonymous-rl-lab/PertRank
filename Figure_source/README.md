# PRW v48 publication figures

Render the figures directly from this repository, without running the scientific experiments or preparing the large reservoirs:

```bash
python -B Figure_source/render.py ../prw-v48-figures --workers 3
python -B Figure_source/render.py ../prw-v48-figures --check-only
```

Use the pinned dependencies in the repository `requirements.txt`, and a new output directory outside the repository for a render. The 48 frozen display-input files are included in `v48/` and match the authoritative v45 scientific release byte for byte.

The v48 renderer rebuilds all five main figures, ten supplementary figures and the graphical abstract from their numerical sources. No figure starts from retained PDF artwork. The old PDF-label replacement step is not used. The final publication outputs are 15 figure PDFs under `LaTeX/figures/` and the graphical abstract PDF and 300 dpi PNG under `Submission/`. Editable SVGs in `Editable_SVG/`, 300 dpi previews in `Preview_PNG/`, source-value tables and detailed audits are included in the output.

Every completed run verifies all 17 publication files against fingerprints obtained from the v48 figure edition. PDF pages are compared in RGB at 144 dpi; the graphical abstract PNG is checked at its native dimensions in RGBA. Pixel comparisons use the pinned dependency versions. `--check-only` validates an existing output tree without writing or rendering files.

## Full-launcher compatibility

The root full workflow continues to call:

```bash
python -B Figure_source/render.py ../results/figures --from-plots ../results/journal/plots
```

`--from-plots` confirms and records the historical journal-plot directory. To produce the v48 appearance, the final publication graphics are rebuilt by `v48/build_figures.py` from the unchanged frozen inputs rather than copied from those old plot files. This is explicit in `Publication_Figures_v48.json`. The journal's original scientific scripts and their outputs remain intact. The quick and prepare interfaces retain their previous behavior.

The lower-level `v48/build_figures.py` entry also exports 16 PDFs, 16 SVGs and 16 matching 300 dpi PNGs in one flat directory, together with its independent checks. See `v48/README.md` for that display-only interface.
