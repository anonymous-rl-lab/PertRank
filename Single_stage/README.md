# Single-stage evidence

The publication runner calls `prepare.py` to restore the five native-comparator panels into its working directory. `run.py` recomputes native scoring and the D3 and sci-Plex3 program experiments. The top-level README gives the shared workflow. To run just these two steps from the repository root, use two new working directories.

```bash
python -B Single_stage/prepare.py ../single-inputs
python -B Single_stage/run.py ../single-inputs ../single-results
```

| Material | Contents and scope |
| --- | --- |
| T-cell genetic screens | The complete original effect matrix for every retained candidate and query in each of five panels, including all five D4 repeats in both states. Candidate and gene IDs, own-target exclusions, query blocks, reference memberships and bootstrap weights retain their original values and dtypes. The mechanism and estimator workflows share these arrays. |
| Mixscale and rvalues | For each valid directed query, retain candidate identities and original double-precision scores for every eligible candidate at or above the published Kth cutoff, including the entire tie. Native rvalues retains the original conjugate memberships, baseline query scores and valid-direction masks. The program recalculates tie-adjusted memberships, checks them against SHA-256 fingerprints from the complete v45 score grids, then recalculates individual query scores, means and block-bootstrap intervals. These records support the published cutoffs. Lower scoring candidates and their below-cutoff order are available in the full archival inputs. |
| D3 program experiment | Recomputes the fixed-arm, permutation and interaction analyses from original-precision sufficient statistics and retained reference projections. The core replay verifies 37 numerical arrays and 2,399 summary values. |
| sci-Plex3 program experiment | Reassembles original-precision inputs and reference projections for the culture comparisons. Recomputes program selection and responses and checks 40 arrays and 11,619 numerical fields. Both program experiments use the original native ASH posterior means. |
| VIPerturb-seq | `vip_result.json` is the original stage-7 result object from the VIP replay. It records 719 candidates and the Note S1 result. It is a retained reported result. |

The native preparation archive uses reversible byte shuffling and XZ compression. Integer block multiplicities and draw-specific query totals restore the original bootstrap weights. An exact dictionary encodes repeated native rank scores. Every restored journal array is checked against the hash of its numerical bytes. The program archive deduplicates identical objects by hash. Deterministic formulas restore 30 derived arrays and all 110 included file hashes are verified. Shallow expression moments reproduce the intended computations while retaining much less information than the individual cells. R model refits and raw count processing require their original inputs.

## Provenance and expanded analyses

The v45 companion archive `PRW_v45_Reproducibility.zip` has SHA-256 `cfdf7711febebd6799a11f820f8a9f19cdf37b67c6198c2b230681da1bc3f873`. The two v45 manuscript data attachments together supply the same complete folder. After extracting that archive, the wider native score grids, fit preparation materials and R diagnostics are under `PRW/Data_S1/source_data/v35/native_baselines/`. Original single-stage tasks, upstream preparation, code and their version-specific requirements are under `PRW/Single_stage/PertRank/`. The original VIP source archive is under `PRW/Single_stage/VIP/`. For the native R package versions, commits, failure diagnostics and data-access identifiers, see the archived component READMEs, the manuscript Key Resources Table and Note S8.

With the expanded manuscript archive available, verify the reduced inputs directly against the full native score grids. The comparison tests 50 panel arrays and every one of the 308,912 retained native or reference score entries.

```bash
python -B Single_stage/check_native_sources.py ../archive/PRW ../single-inputs
```
