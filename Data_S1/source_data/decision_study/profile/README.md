# Whole-profile allocation and selection diagnostics

These are post hoc analyses of the same retained measurements. The four profile priorities below use the same 1,000 coordinates. The added policies and their interaction are distinct from the original eight-arm comparison, its multiplicity rules and the allocation × final scoring experiment.

## Run

Extract Data_S1 and Data_S2 as siblings. Install the dependencies and wheel listed in Data_S2/README.md. From Data_S1/source_data, choose a **new** output directory outside the package and run:

    python -B decision_study/profile/build.py . ../../../out/profile --workers 3

Both paths can be absolute. The script restores the fixed-panel inputs to a temporary directory, evaluates the policies, then writes the eight tables provided in results/. No new fits of ASH or other native estimators are needed.

## Allocation rules and endpoints

Each of two 50-gene panels covers four screens. Panel 1 has 32 paired pilot inputs per screen (seeds 55026–55057); panel 2 has 64 (20314211–20314274). These are the recorded cell-order seeds in calibration.json. Ten cells per candidate form the pilot; the total averages 30 per candidate. BA and the four profile-based rules select the same number of recipients (approximately 40%) and assign the same multiset of additional depths. Uniform gives all candidates 20 additional cells.

- **aI**, **aM**: rank by the observed squared norm of the pilot mean contrast per coordinate in Euclidean or control geometry, respectively.
- **wI**, **wM**: rank by reliability in the corresponding metric, clipping one minus estimated noise energy divided by observed energy to [0,1], with zero weight at zero energy. wM corresponds to Reliability in the eight-arm experiment.
- **BA**: boundary-aware selection adds expected standard-error reduction and query-specific position terms. **Uniform** and **BA** are the two common controls.

M uses the geometry coefficient calibrated once on the full 50-gene pilot. With calibration fixed, wM does not rank by any query-specific cutoff or predicted error reduction. The experiment did not test calibration without queries. All policies use geometry scoring with this same coefficient after updating target moments at the actual selected depths. Each candidate contributes a prefix of its own recorded cell order. Only evaluation uses the reference. The code checks original allocation hashes and precision for BA, Uniform and wM, and original response utility for BA and Uniform. For the first input in every screen and panel, it verifies all six sets of predictions by recomputing at the assigned depths.

- **allocations.csv**: 384 inputs × six policies. p25 is fractional P@25. response is the mean directed reference effect per nominated candidate, divided by the gene's online-control SD. Both endpoints average equally over genes and directions and use fractional inclusion at boundary ties.
- **paired.csv**: differences of the named policies, with p25 in percentage points and response in online-control SDs. Each screen contributes its mean paired input difference; point gives the four-screen average. The lo and hi columns are pointwise conditional 95% percentile limits from 10,000 draws of paired inputs within screens. NumPy default_rng is reset to 2026121537 per panel; screens are drawn in alphabetical order using common indices across policies and endpoints. No multiplicity adjustment is applied. These limits condition on the observed screens, panels and references. They may differ slightly from intervals for the original comparisons using different draws.
- **interaction.csv**: exploratory difference of differences (wM − wI) − (aM − aI), computed after the pairwise comparisons from the exported pilot-level results, using the same bootstrap design. Geometry changes only in the allocation priority; final scoring is fixed throughout.

## Conditional diagnostics

- **priority_order.csv**: for the 384 full-panel inputs, independently reconstruct the noise term and check that sorting by observed energy divided by noise gives the same ordered recipients and the same assignment as reliability. The recorded minima, cutoff weights and gaps verify the conditions at the observed cutoffs. This comparison concerns the fixed-count allocation by pilot weight alone, not the numeric scale of final query scores or BA priorities.
- **s15.csv**, **s15_by_source.csv**: per pilot and per screen, respectively. In each input, B is the sum of pairwise order-reversal bounds across the strict BA recipient cutoff. upper_frac is the bound on the expected fraction of recipients replaced under uniform sampling of five genes without replacement from 50. The script checks common recipient eligibility and a strict full-panel cutoff. fixed_partition_replaced is the observed mean fraction replaced in the ten fixed five-gene groups from allocation/results/groups.csv. Both quantities compare subset BA with full-panel BA. One fixed partition does not estimate the expectation over random partitions with replicate uncertainty. Neither quantity describes BA versus wM.
- **program.csv**: 72 sci-Plex3 tasks paired across methods by cell line, culture direction, program and query direction. raw and ash are geometry minus Euclidean increments at the corresponding readout, inter is ash minus raw, and app is original PertRank minus native program ASH. Each is a difference in input-control program SDs. n counts paired lists per method. The two culture directions reuse the same cultures; omissions overlap.
- **D4.csv**: geometry minus Euclidean P@25 differences (percentage points), averaged over the 300 responsive queries per state for each of five disjoint inputs. The inputs are not additional donors.
