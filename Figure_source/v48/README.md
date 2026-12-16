# PRW v48 publication figures

This self-contained directory regenerates Figures 1–5, Figures S1–S10, and the graphical abstract. The original numerical inputs are frozen tables from the official PRW v45 release. Figure 1A additionally displays two existing D3 contrasts from the retained S1/S5 inputs; their source rows and unit conversions are recorded in `source_data/figures_shared/Figure_1A_contrasts.csv` and checked by `audit_main.py`. No model fitting, new experimental analysis, network access, or original author workspace is needed.

## Rebuild all figures and their checks

Use Python 3.10 or later and the packages in `requirements.txt`. The exact versions used for this release are recorded in `requirements-locked.txt` (Python 3.12.16).

From this directory:

```bash
python -B build_figures.py --output ../rendered_figures --workers 3
```

The output directory contains 16 vector PDFs, 16 editable SVGs, 16 matching 300 dpi PNGs, the plotted-value ledgers, and `Figure_Render_Receipt.json`. The `audit` subdirectory records source-file reads and the independent display-data checks. The runner verifies the frozen inputs and key numerical identities; it does not refit models or resample cells.

Copy the `Figure_*.pdf` and `Supplementary_Figure_*.pdf` files into `LaTeX/figures/`, and `Graphical_Abstract.pdf` and `Graphical_Abstract.png` into `Submission/`, before recompiling the paper. The delivered manuscript already contains these revised figures.

## What is included

- `source_data/`: the original files needed by the renderers, plus the two-row source-linked Figure 1A table.
- `supp_1_5_data/`: the archived numeric inputs for the previously retained supplemental figures; `PROVENANCE.json` records their original locations and hashes.
- `audit_main.py`, `validate_supp_6_10.py`, and `check_graphical.py`: source-hash and display-data checks. The S1–S5 renderer performs its own arithmetic and input checks.
- `STYLE.md`: figure dimensions, typography, and color rules.
- `INPUT_MANIFEST.json`: the paths, sizes and SHA-256 hashes read by the rendering pass.

Historical method names can remain in immutable data keys and filenames. All figure display labels use PRW. The obsolete PDF-label replacement script is intentionally not part of this release; new figures are rendered directly with their final labels.

## Relationship to scientific reproduction

This directory is the v48 publication display layer inside `PRW_v48_GitHub.zip`. The root `reproduce.py` retains the scientific reproduction interfaces. Its numerical inputs and original scientific scripts derive unchanged from the authoritative `PRW_v45_GitHub.zip` (SHA-256 `6b047bc4073441261ce823bf83fe28703d257e4bc880f5f9ec6f3a4293747447`). The original numeric files are unchanged; the Figure 1A table is a source-linked view of already retained results.

The v48 display change adds the fixed-readout geometry contrast and the fixed-weight compression contrast to Figure 1A, with separate comparison labels and a common same-screen P@25 unit. It does not change model fits, measurements or original analysis outputs. The historical larger `PRW_v45_Reproducibility.zip` is required only for the optional `--strict-upstream` archival workflows, not for the current full, quick, prepare, or figure-only commands.

The S1 empirical ranges, S4/S6 inverse-depth ranges, and conditional effect intervals keep their original statistical meanings. The six program method arms and all negative or null contrasts remain visible.
