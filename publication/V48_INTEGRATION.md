# v48 integration checks

The v48 release updates the figure presentation and manuscript-facing reproduction information. It preserves the numerical implementation, frozen analysis inputs and scientific outputs of the v47 code archive. The numerical API remains `0.2.0+v35`.

## Scientific input and implementation identity

All 121 distributed scientific files in `Data_S1/`, `Data_S2/`, `Single_stage/`, `analysis/` and the dependency/build metadata were compared byte for byte with `PRW_v47_GitHub.zip`. All matched. Eight scientific orchestration functions in the root launcher have identical Python syntax trees. `V48_SCIENTIFIC_IDENTITY.json` records the comparison and hashes. The original display-input verification against the authoritative v45 scientific release remains in `Authoritative_v45_Figure_Input_Audit.json`.

## Checks repeated for this revision

- The original distribution manifest passed, including the 719-candidate VIP record. Input restoration decoded all four two-stage reservoirs, the native ranking inputs and the program inputs; the reconstructed journal verifier checked 468 scientific files.
- The independent Table 1 builder reaggregated and checked all 16 printed values from retained contrasts and screen means.
- The source-level publication check verified 834 supplemental values across 25 tables, 119 main-figure labels, 75 candidate omissions and the 384 recovery pilot records. Table S4b now prints the direct rounding of 0.0194988785822 as 0.019; all 834 table entries agree at their printed precision. `table_corrections.csv` retains the resolved correction without changing the source value.
- The package built and installed into an isolated external directory. The installed single-stage API passed the Replogle and T-cell fixtures. The installed two-stage API passed the synthetic interface checks and reproduced the RPE1 panel-1 first-pilot BA/GG example (P@25 0.320800000).

Figure rendering and manuscript-source matching use the commands below. Their current receipts are separate from model-fitting and cell-replay results. This revision did not refit native R models or restart calculations from raw single-cell count matrices.

## Reproduction scope

Native Mixscale and rvalues checks reconstruct shortlist membership, cutoff ties, P@K and paired comparisons from saved fitted outputs. Native R refits need the original fitting inputs and environment in the identified full archive. Program comparisons likewise use the retained native ASH outputs. The source-map and module receipts identify which calculations are recomputed. The two-stage full workflow remains available to repeat the fixed-reservoir decisions; it is not needed merely to regenerate Figure 1A.

The executable software is under `Data_S2/pertrank/` and `Data_S2/pertrank_decisions/`. Run `python -m pip install .` at the repository root to install both APIs. No `Software/` subdirectory is required.

## Commands

Run in Python 3.12, from the repository root, using new output directories outside the repository:

```bash
python -B reproduce.py --verify-only
python -B reproduce.py ../prw-inputs --prepare-only
python -B ../prw-inputs/PRW/Data_S1/reproduce.py --hashes-only
python -B Figure_source/render.py ../prw-v48-figures --workers 3
python -B Figure_source/render.py ../prw-v48-figures --check-only
python -B publication/check.py --root ../prw-inputs/PRW --figures ../prw-v48-figures/LaTeX/figures --paper ../PRW_v48_CellSystems_Paper.zip
```

The manuscript check reads the LaTeX tables, verifies numerical figure labels and compares all 17 publication graphics against the current pixel contract. The matching paper archive contains `LaTeX/main.tex`, `LaTeX/SI.tex`, `LaTeX/figures/` and `Submission/`.
