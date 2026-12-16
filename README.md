# Profile Reliability Guides Perturbation Screening

This repository reproduces the v48 publication analyses for shallow single-cell perturbation screens. It includes the scientific scripts, the fixed panels and references, the retained genetic and drug-program inputs, and the evidence behind the paper displays. The full publication run works offline after the Python dependencies have been installed. Its defaults are the same commands printed in STAR Methods and Note S8.

## Release v48

This release pairs the v48 manuscript with its reproducible calculations and figures. Figure 1A now displays the two D3 comparisons separately: geometry minus Euclidean weighting at a fixed original readout, and compressed minus original readout at fixed geometry weights. Table S4b uses the directly rounded upper interval limit of 0.019. The source estimates, algorithms and experimental outcomes are unchanged from the v47 release.

The scientific implementation and data derive from the authoritative `PRW_v45_GitHub.zip` (78,971,159 bytes; SHA-256 `6b047bc4073441261ce823bf83fe28703d257e4bc880f5f9ec6f3a4293747447`). The original 48 display inputs were independently decoded and verified in `publication/Authoritative_v45_Figure_Input_Audit.json`. The v48 integration record states which checks were repeated for this revision.

The paper release is v48; the unchanged numerical API retains its original software version `0.2.0+v35`.

## Run

Use Python 3.12, with assertions enabled. From this repository's root, set up an environment outside the repository. Use a new external output directory for each run.

```bash
python3.12 -m venv ../prw-env
source ../prw-env/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py ../prw-full --workers 3
```

For the lighter numerical replay, run

```bash
python -B reproduce.py ../prw-quick --quick --workers 3
```

The first output to inspect is `receipt.json`. The full run also writes `journal/receipt.json`, `rankings.json`, `external_rna/summary.json`, `single_stage/native_scoring.json`, `single_stage/programs/REPORT.json`, `recovery/full/summary.csv`, `publication_checks.json` and `figures/`. Figures are verified against the v48 publication graphics. The workers option accepts integers from one to four.

For independent comparison with the article itself, supply the manuscript **source ZIP** using `--paper /path/to/PRW_v48_CellSystems_Paper.zip` on either numerical command. The verifier checks the LaTeX table values and the printed figure labels. Publication artifacts and result data are kept separate.

| Additional command | Purpose |
| --- | --- |
| `python -B reproduce.py --verify-only` | Verify the distributed SHA-256 manifest and the original VIP result using the Python standard library. |
| `python -B reproduce.py ../prw-inputs --prepare-only` | Restore the arrays and source tables for inspection, secondary analysis or independent running. Read the expanded tree in `../prw-inputs/PRW/`. |
| `python -B reproduce.py ../prw-history --strict-upstream --upstream-archive ../PRW_v45_Reproducibility.zip` | Run the publication workflow, then the nine original historical workflows with their original machine-dependent fingerprint tests. The accompanying full v45 archive is used only by this optional mode. The runner verifies its recorded SHA-256 before use. |

## Render the v48 figures without rerunning experiments

The figure-only command works directly from this repository; `--prepare-only` is not required for it.

```bash
python -B Figure_source/render.py ../prw-v48-figures --workers 3
python -B Figure_source/render.py ../prw-v48-figures --check-only
```

The first command rebuilds all figures from their frozen values, runs the display-data checks, writes 15 PDFs to `LaTeX/figures/` and the graphical abstract PDF/PNG to `Submission/`, and verifies all 17 publication files against v48 pixels. Editable SVG files, plotted-value tables and audit receipts are also saved.

The full scientific launcher still passes `--from-plots ../.../journal/plots` to the figure entry point. This compatibility argument records the historical journal-plot directory; the final v48 display is rebuilt by `Figure_source/v48/build_figures.py` from unchanged frozen inputs. Historical PDFs are not relabeled or copied over the new figures. The original scientific plotting scripts remain intact for the journal workflow.

## What each analysis starts from

| Paper evidence | Local starting point and what runs |
| --- | --- |
| Results 1–3, Notes S1–S4 | Control spectra, axis moments, per-query candidate effects, weights, exclusions, query blocks, reference memberships and independent RNA measurements. The pipeline recomputes the D4 unweighted/Euclidean/PRW rankings in both states, four external-RNA ranking arms in each of three source donors, conditional intervals, exchanges at the cutoff and candidate evidence. The GBP1 omissions and related paper displays are checked against the source tables. VIP is checked against its original stored result. |
| Native method comparisons | Mixscale and rvalues start from previously fitted scores. All candidates at or above each published cutoff, including the full boundary tie, carry their original scores. The code independently rebuilds memberships, P@K and contrasts. Failed directions keep their original masks. Complete score grids, native R fitting materials and installation records remain in the full v45 archive. |
| Results 4, Note S5 | Frozen sufficient statistics, fitted program outputs and the held-out reference projections drive the D3 and sci-Plex3 program calculations. The six readout and weighting combinations and separate-culture outcomes use their original numerical inputs. |
| Results 5, Table 1, Notes S6–S7 | The fixed reservoirs preserve normalized cell-level query readouts, whole-profile inner products, projections, calibration and held-out reference for all four screens and both panels. Pilot selection, allocations, final scoring, random assignment and abundance-weighted recovery run locally. The 30-cell experiment replays the full factorial. The 20- and 25-cell Table 1 values are built from the original paired contrasts at those budgets. |
| Tables, figures and Note S8 | `publication/` holds the manuscript display checks and the resolved table rounding correction. `Figure_source/` gives standalone plotting commands. All 15 main/supplemental figures and the graphical abstract are rendered from frozen numerical inputs; no retained artwork or PDF label replacement is used in the v48 publication display. [Data provenance and paper coverage](publication/DATA_PROVENANCE.md) identifies the original studies, accessions and evidence level for each analysis. |

## Data storage and origins

The original studies supply the sequencing reads and primary expression atlases. This distribution retains the quantities needed for the specified comparisons. Shared geometry is stored once per screen. Restoration of the two-stage reservoirs checks the exact original NPZ files and their historical delta representations. Other retained arrays are checked by data type, shape and SHA-256 of their decoded numerical bytes. Native comparator scores use a top-K-sufficient representation. It supports the published cutoff; larger cutoffs or refitting require the complete original inputs.

Package dependencies are pinned for the article workflow. The original distribution's private review notice is included under `Data_S2/LICENSE`. For import and installation of the ranking and allocation APIs, see the software packaging instructions below. Third-party components and study data retain their own terms.

## Archive compatibility

The full v45 companion has SHA-256 `cfdf7711febebd6799a11f820f8a9f19cdf37b67c6198c2b230681da1bc3f873`. It supplies previous exploration trees, the VIP development bundle, native fitting materials and the optional historical strict workflows. The historical source manifest and version identifier are also archived in [Zenodo](https://doi.org/10.5281/zenodo.24298402). In the historical v45 record six of the nine original workflows met their strict byte-level tests on the validation host. The other three have separate numerical diagnostics in the full companion. The inherited v45 publication and quick workflows have their own receipts. The current integration record distinguishes checks repeated for v48 from inherited scientific results; see `publication/V48_INTEGRATION.md`.

## Software

[Software details](Data_S2/software.md) document the APIs and original tutorial inputs. The source build exposes `pertrank` and `pertrank_decisions`. To install the APIs in an environment with their dependencies, run `python -m pip install .`. The publication launcher imports the bundled source itself and does not require a separately installed copy of the PRW software.
