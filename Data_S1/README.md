# Journal analyses and source data

Use the repository README for installation and the primary reproduction command. This directory contains the paired comparisons and the cell-profile inputs for the figures, tables and Notes in the article. The directory names in the source map retain the labels used in the paper. Each result has a named data source.

The root launcher prepares a runtime tree before running the analyses. For individual modules, work inside that prepared tree with the dependencies installed. The journal runner accepts a new external output directory:

```bash
python -B Data_S1/reproduce.py ../prw-journal --workers 3
python -B Data_S1/reproduce.py ../prw-journal-full --workers 3 --fixed --plots
python -B Data_S1/reproduce.py ../prw-records --records
```

The first two commands use the Data S2 reservoirs and calibration inputs. The second command includes the fixed-budget and assignment checks and generates manuscript plot inputs. The third command starts the budget analysis with per-pilot allocations, scores and group counts. It recalculates the equal-screen summaries, contrasts and paired bootstrap intervals; it also repeats the target and program mechanism analyses and independently checks the four depth tables. See `source_data/EVIDENCE_MAP.csv` for the article exhibits and `source_data/depth/paired_inputs/README.md` for the depth inputs. The receipt in each output folder identifies the calculation performed.
