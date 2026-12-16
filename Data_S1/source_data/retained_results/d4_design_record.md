# D4: analysis design, access order and decision rules

Paths in this record are relative to the Data S1 `source_data/` directory. The two states are from the same donor. Each state has its own candidate pool, planning panels and reference. A difference between their estimates does not isolate stimulation.

## Stimulated cells: order of measurements and access

The 8-hour analysis retained 561 candidates on 13,394 weight coordinates. Each target contributed 100 planning cells, five disjoint inputs of 20 cells and a 100-cell reference. Separate sets of 2,000 non-targeting controls centered shallow and reference measurements. The planning diagnostics used two further sets of 1,000 controls. Input and reference roles were assigned before expression decoding. No cell served on both sides.

The table transcribes the study's recorded sequence for **11 October 2026 (UTC)**. It identifies which data could contribute to each step. The initial OSF registration identifier is `t926w`. A source ZIP referenced by the protocol was absent from the inspected initial registration attachments; the prepared ZIP was deposited in the associated project before input release.

| UTC | Event |
|---|---|
| 03:05:38 | Timestamp of initial Stim registration |
| 03:47:12 | Source ZIP deposited in the associated project |
| 03:58:35 | Approval confirmation recorded in the execution log |
| 03:59:14.917 | Input release recorded |
| 03:59:15.800 | First source identity check |
| 04:15:33.439 | Metadata-based cell roles fixed |
| 04:33:03.724 | Input-control expression decoding began |
| 04:47:07.550 | Fixed TRADE adapter classified as not evaluable |
| 05:42:33.274 | Prediction manifest created |
| 10:45:53.316 | Version 1 of prediction ZIP created on OSF |
| 10:52:53.309 | Evaluation receipt recorded |
| 10:56:07.383 | Reference release recorded |
| 10:57:55.706 | Evaluation-control decoding began |
| 10:58:39.530 | Main reference expression decoding began |
| 11:29:10.441 | Independent evaluation check completed |

The recorded prediction deposit includes complete predictions for evaluable methods, cell roles and mechanism indices. The original file-version comparison reported a matching ZIP digest. The ZIP and its embedded manifest are separate objects:

| Object | Bytes | SHA-256 |
|---|---:|---|
| Prediction ZIP, version 1 | 377071932 | `8f6f231006f2a93773f6c092466458014a6b443ff38b951b9732579b448902d1` |
| Prediction manifest | 30503 | `1e9facee2137befd6e354055d10e96ba5d64da7545d7fcaf7d22181359913bc8` |

These identifiers refer to the original prediction deposit, not the distributed Data S1 and S2 archives. This chronology summarizes the study record and does not reproduce the private logs or deposit. The registration timestamp and execution-log confirmation do not independently establish the OSF approval time. Completion of the separately specified linked registration and approval for evaluation was not independently verified. The analysis rules and prediction files were unchanged.

## Prespecified primary and gated comparisons

At fixed original-coordinate readout, let G and E denote PertRank and Euclidean weights. The responsive-panel criterion required an observed P@25 difference G minus E of at least 0.01, a positive 95% lower bound, and no input group with all weights zero; 0.02 marked a higher threshold. Both states met the first criterion, only rest the second. Point thresholds apply to the observed difference, not to the lower confidence bound.

The nominal 95% intervals below use 2,000 paired draws of 30 planning-derived query blocks (seed 2026). Inputs are averaged within a donor state and are not additional biological replicates. PR_M is the Pearson-residual metric adapter, applied to the common original-coordinate output.

| Contrast (P@25 units) | Rest | Stimulated |
|---|---:|---:|
| G minus E, responsive | 0.02352 [0.02142, 0.02631] | 0.01515 [0.01309, 0.01787] |
| G minus E, expression terciles | 0.00544 [0.00296, 0.00764] | 0.00476 [0.00315, 0.00620] |
| G minus PR_M, responsive | 0.01024 [0.00772, 0.01270] | 0.00664 [0.00537, 0.00813] |

For Stim, passing the primary criterion opened the two secondary tests at one-sided 0.025 each. The zero-null restricted wild-cluster test used one Rademacher sign per query block, CR1 studentization recomputed in each of 9,999 draws (seed 20261011) and the plus-one tail convention. The PR_M comparison gave p = 0.0001. The formal test is distinct from the nominal intervals.

The TRADE scalar fit failed for ENSG00000167130 in the third of five inputs (zero-based index 2), using all 13,394 valid genes. The ashr/mixSQP error was `mixsqp_rcpp: solve(): solution not found`. A retry from the same random state reproduced the failure. The comparison required complete coverage, so the remaining fits were stopped before reference release. No partial-cohort scores, fallback weights or substitute optimizer were used. H2b remained unevaluable and its error allocation was not reassigned. The subsequent sensitivity changed the mixSQP likelihood stabilization from 1e-6 to 1e-4, altering the objective; it does not replace H2b.

See `manuscript_tables/SN12.1.csv` and `SN12.2.csv` for rest, `manuscript_tables/SN14.1.csv` and `SN14.2.csv` for Stim, and `manuscript_tables/SN18.1.csv` for the later sensitivity.

## Stimulated cells: two secondary predictions and subsequent diagnostics

**Panel dependence.** In the prespecified secondary contrast, each panel contained 300 genes; six genes were shared. The responsive and expression-tercile increments were 0.01514832 and 0.00476184. Their paired difference was 0.01038648 (nominal conditional 95% interval [0.00755172, 0.01439410]). Each of 2,000 resamples used the same block multiplicities for both panels, drawn from the 30 planning-derived blocks of the 594-gene union. Overlapping genes were thus paired, and queries retained equal weight within each panel. Both panels were represented in every draw. The interval is from the paired record and cannot be recovered by subtracting the separate interval endpoints.

**Planning alignment.** For each target, h_A and h_B are profile differences from two 50-cell planning halves, each centered on a distinct 1,000-cell mechanism-control mean. U contains five orthonormal input-control directions. For G = 13,394 genes, define

    d_I = (h_A' h_B) / G
    d_P = (h_A' U U' h_B) / G
    V_20 = C_planning / 20 + C_input_control / 2000
    alignment = d_P / d_I - tr(U' V_20 U) / tr(V_20)
    signal_to_noise = d_I / (tr(V_20) / G)

The C matrices are per-cell covariance estimates. The projected fraction is not clipped. For 539 candidates with positive d_I, each index used average-tie ranks divided by 539. The prespecified regression of full-pool reference-supported membership change on alignment rank adjusted for signal-to-noise rank and excluded each query's own target. The 22 targets with nonpositive d_I were excluded from regression only.

The subsequent contribution analysis split normalized alignment ranks at 1/3 and 2/3 (179, 180 and 180 candidates). The other 22 formed an unclassified group. Membership probabilities were computed on the full eligible pool, not separately in each group. Net contributions in reference-supported places per 25 were +0.235400, +0.311813, −0.171497 and +0.002993, respectively. The displayed values sum to +0.378709 after rounding. See `manuscript_tables/SN15.1.csv` and `manuscript_tables/SN15.2.csv`.

**Own-gene expression.** In a separate post hoc analysis, let c and t denote the two-half averages of the own-gene control and planning target means, respectively, on the normalized log1p scale. Of the 561 targets, 66 lacked this coordinate and 183 had c < 0.10. Among 312 with c ≥ 0.10, 291 had a negative target-minus-control contrast in each half and t ≤ 0.80c; the other 21 did not meet both conditions. The ratio threshold concerns means on the transformed scale, not a percentage change in transcript counts.

The classification used planning data and mechanism controls, not the reference. Original Stim outcomes had already been examined. Full-pool accounting retained the original rankings. The restricted task instead reranked both methods and the reference on exactly the same subset, preserving the original weights, inputs, direction pairs and K = 25. For the 291 candidates with consistent suppression, the responsive-panel G minus E increment was 0.015949 [0.014187, 0.018429]. See `manuscript_tables/SN16.1.csv` and `manuscript_tables/SN16.2.csv`.

## Provenance of these summaries

Historical study records (section numbers below identify the source manuscripts, not navigation within the current supplement):

- The archived PertRank supplementary methods and results of 16 November 2026, SN14.1–SN14.3, document cell roles, primary and gated criteria, and the exact paired panel contrast (SN14.3, S1). SN14.5–SN14.6 and the UTC event table record the TRADE failure, access sequence and file digests. SN15.1 and SN16.1 document the two group definitions. SN18.2 describes the later numerical sensitivity.
- The subsequent supplement of 17 November 2026 restates the paired comparison on p. 38 (SN14.3), the numerical and access decisions on p. 39 (SN14.5–SN14.6) and the definitions in SN15.1 and SN16.1. The S1 interval above is transcribed from these concordant records; the separate panel estimates can also be checked to their displayed precision in [the Stim contrast table](../manuscript_tables/SN14.2.csv). No original union-block draws are included here.
