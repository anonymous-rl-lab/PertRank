# PertRank model interface

The same model supports a single observed sample and a pilot followed by
a budgeted second sample. Source adapters define the measured coordinates,
cell roles and biological eligibility. The model computes reliability,
chooses additional sample counts and ranks candidates. Evaluation uses a
separate held-out object. The numerical kernel is in
`pertrank_decisions/engine/fixed_target_engine.py` in the distribution.

## Use the bundled model

The numerical code is included under `pertrank_decisions/`. Use the repository's Python environment. From this directory, run

```sh
python -B -m pertrank_decisions.demo
```

Other Python programs can import the local package when this directory is on their module search path.

```python
from pertrank_decisions import PertRankModel, HeldoutReference, panel_from_cells
model = PertRankModel(k=25)
```

The synthetic example checks a query outside the weight coordinates,
fractional ties, a user policy, integer budget and capacity checks,
pilot retention, reference ordering and equivalent program calculations
from individual cells and a full covariance matrix. Synthetic numbers are
interface checks, not performance estimates.

To include a real fixed-panel example, point the demo to the directory
containing `caches/` and `baseline_confirmation/`. For example, from the restored fixed-panel data directory, use:

```sh
python -B -m pertrank_decisions.demo --fixed-root .
```

This replays the first RPE1 input of panel 1 with the recorded pilot
coefficient, boundary-aware allocation (BA) and geometry scoring.
Expected P@25: 0.3208. Expected utility: 0.160048578. It does not use
reference cells for calibration or selection.

## Prepare an online panel

`panel_adapter.panel_from_cells` accepts normalized measurements. Keep
candidate, online control and geometry control cells disjoint. Use the
same feature order and units in all three inputs. Exclude the evaluation
sample upstream. For new data, define these roles and the query set before
evaluating predictions. The adapter cannot verify cell IDs across separate
input files.

```python
from pertrank_decisions import panel_from_cells, PertRankModel, HeldoutReference

panel = panel_from_cells(
    X, C_online, C_geometry,                # N x M x F; controls: cells x F
    candidate_ids=candidate_ids,            # N unique names
    query_ids=query_ids,                    # Q unique names
    weight_features=weight_indices,         # G distinct indices within F
    readout_map=R,                          # F x Q, gene indicators or coefficients
    eligibility=eligible,                   # N x Q boolean; False excludes
    n_directions=5,
    programs=False,                         # True if R defines programs
)
```

The adapter selects control eigenvectors on G coordinates, centers the
targets on the online control mean, and prepares Gram matrices, projections
and per-cell readouts. Control variance is measured on the resulting
per-cell scores. A readout need not lie in the weight coordinates. Choose
the weight features and units in preprocessing; no library-size
normalization or feature selection is inferred. The adapter is for aligned
matrices; use `engine.online_from_npz` for the supplied fixed-panel caches.
Other adapters can construct `OnlinePanel` directly under the same contract.

## One-stage ranking

```python
model = PertRankModel(k=25)
state = model.fit(panel, observed, beta=0.8)
ranked = model.rank(state, weighting="G")
baseline = model.rank(state, weighting="E")
external = model.rank(state, weighting="G", readout=aligned_estimates)
```

`observed` is one vector of unique cell indices per candidate (minimum two
cells). Omitting it uses **all** online cells. Specify an externally fixed
coefficient in [0,1], or use the default `beta=None` for the kernel's
two-way split-half calibration (at least four cells, in the supplied
order). The coefficient in this example is illustrative. Calibration uses
the online queries and mask; conditional on that coefficient, each
candidate's scalar weight is shared across queries. The immutable fitted
state retains selected indices, observed moments, control summaries, IDs
and the mask. It does not retain unused cells or evaluation data.

For sample moments T, geometry uses M = I − βUUᵀ. The kernel compares
profile energy A = yᵀMy/G and noise N = tr(MV)/G, including online
control-mean uncertainty (geometry covariance scaled by the online-control count), and computes clip(1 − N/max(A, 10⁻¹⁵), 0, 1)
for A > 0 and zero otherwise. `weighting="G"` uses the fitted coefficient,
`"E"` uses zero and `"U"` uses unit weights. Scores equal the readout
matrix multiplied rowwise by these weights. An external estimator may
supply an aligned N × Q matrix in the same units and order, estimated on
the corresponding observed cells. This interface does not fit the
external estimator. An optional `eligibility=` mask may narrow the
original gene eligibility.

For a post-fit projection from Q aligned gene coordinates to P programs:

```python
program = model.rank(state, programs=L, control_covariance=C,
                     query_ids=program_names, eligibility=program_mask)
```

L is Q × P. C is the measured full Q × Q online control covariance in
the fitted readout coordinates. The program effect is R L for the
candidate-by-query readout R, with variance diag(Lᵀ C L). Specify a
separate N × P eligibility mask. This projection changes the final readout
only. To **allocate for programs**, set the adapter's readout map to
program coefficients before fitting the pilot; this measures the pilot
variance of the per-cell program scores as well.

## Additional sampling and final ranking

```python
pilot = model.pilot(panel, pilot_indices)  # same estimator as fit()
add = model.allocate(pilot, total=B2, cap=cap, policy="BA", weighting="G")
# Collect exactly add[j] new measurements for each candidate j.
final = model.refit(pilot, expanded_panel, expanded_indices, allocation=add)
ge = model.rank(final, weighting="E")  # G allocation, E scoring
gg = model.rank(final, weighting="G")
```

B2 is the **total number of additional cells**, not a mean or final
budget. The cap is a common maximum addition per candidate. For a
retrospective reservoir of M cells and a common pilot depth b, use
`cap=M-b`. For a new sample retain the original cells, controls,
coordinates, masks and order. In each expanded index vector put the pilot
indices first, followed by newly observed cells. The caller owns cell
identity and collection; the model checks indices, count increments,
IDs and control summaries. Refit recomputes the same moments on pooled
cells with the pilot coefficient unchanged.

Built-in policies are `uniform`, `BA` and `CF` (capped fractional).
BA and CF use the original boundary acquisition statistic; each query
needs more than K eligible candidates. A user policy is a function
`policy(ctx)` returning a length-N integer vector. It receives the
observed state, pilot weights, boundary utility, candidate IDs, total,
cap and BA active count. The model rejects negative, fractional,
over-cap or nonconserving counts. Built-in policies require sufficient
capacity in their specified active sets. Each scoring rule can be
paired with each allocation without changing the pilot.

## Evaluate frozen predictions

```python
ref = HeldoutReference(heldout_effects, tuple(candidate_ids), tuple(query_ids))
metrics = model.evaluate(ranked, ref)
print(metrics.p_at_k, metrics.utility)
```

Use held-out effects in matching units with exactly the same candidate
and query IDs and order. For program results supply the program IDs
and held-out program effects. `ranked.scores` is N × Q;
`ranked.memberships` is Q × 2 × N (up, down). Exact ties at K receive
fractional membership. P@K is the sum of prediction and reference
membership products divided by K; utility is the membership-weighted
mean signed reference effect in online control standard deviations.
The evaluation object exposes both Q × 2 arrays and their equal means.
