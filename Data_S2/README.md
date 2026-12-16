# Fixed-budget screens

The four source screens supply normalized, control-centered per-cell query effects, whole-profile inner products and projections, eligibility, and a held-out reference. The 50-gene panels use the same perturbation and control pools. These inputs support the pilot, allocation, ranking, random-assignment and abundance-weighted recovery analyses. Primary whole-transcriptome count matrices and sequencing reads remain with their cited source studies.

| Screen | Eligible candidates | Retained cells per candidate | Query genes per panel |
| --- | ---: | ---: | ---: |
| RPE1 | 328 | 80 | 50 |
| K562 essential genes | 680 | 80 | 50 |
| Jurkat | 345 | 80 | 50 |
| HepG2 | 169 | 60 | 50 |

Run the main repository entry point to restore the fixed-panel inputs in its output workspace. For a manual check in a disposable copy of this directory, use the project Python environment and run

```sh
python -B unpack_reservoirs.py .
python -B -m pertrank_decisions.demo --fixed-root .
```

The four source-named XZ files under `packed/` each hold one pair of panels. Identical Gram and projection arrays occur once per source, with the eight binary64 byte planes grouped for compression. The query-effect codec represents values with per-cell integer codes, gene offsets and stored exact corrections. Those codes are an internal lossless representation. The decoder verifies the SHA-256 of every original array before emitting the original NPZ archives and panel delta files. Their SHA-256 values must match `original_files.json`. The calibration records and reference tables are stored together in reference_tables.tar.xz. Restoration checks each table against its SHA-256. Array readouts, reference values, geometry and sampling seeds retain original precision and order. Every restoration was verified under Python 3.12 with zlib 1.4.

`pertrank_decisions/` contains the ranking and allocation implementation used for these results. `API.md` describes the public Python interface. `ASSIGNMENT.md` gives the within-input permutation design. `LICENSE` retains the upstream software notice.
