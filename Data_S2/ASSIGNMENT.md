# Matched-depth assignment comparison

This post hoc analysis isolates **which candidates receive the additional
cells** under the recorded boundary-aware (BA) geometry policy. It compares
guided allocation with random reassignment of exactly the same depth profile,
and compares both with uniform depth. It does not test a null hypothesis or
isolate the incremental effect of control geometry.

## Rebuild from the retained fixed-panel inputs

From the directory containing `analysis/assignment.py`, run:

```sh
python -B analysis/assignment.py RESTORED_ROOT OUTDIR --workers 4
```

Replace RESTORED_ROOT with the original extracted fixed-panel directory
or the directory of 37 restored inputs. The latter can be created from
the compact fixed-panel module by running the following command in the
directory containing its `run.py`, using a new destination:

```sh
python -B -c "from pathlib import Path; from run import restore; restore(Path('../restored-fixed'))"
```

Use `../restored-fixed` as RESTORED_ROOT when running from that same
directory. The script accepts one to four worker processes (default four)
and limits the numerical libraries to one thread per worker. The original
engine requires NumPy and SciPy. Recorded versions: Python 3.12.16, NumPy
2.3.5, SciPy 1.17.0.

## Design and estimands

For each of two fixed 50-gene panels and four sources, reconstruct the
original 10-cell pilot and its recorded geometry coefficient. Retain the
candidate order and each candidate's within-pool sampling order. The
pilot is included in every final sample. All arms have mean final depth
30 and use geometry scoring with the same frozen coefficient, but the
weights and gene effects are recomputed at the realized depth.

- Guided: the archived BA-GG assignment, reconstructed from the pilot.
- Permuted: 128 independent random permutations of the vector of additional
  cell counts within each paired input, including zeroes and any integer
  remainders. Each permutation preserves the total, capacity and complete
  multiset of depths. Only the counts change recipients. Neither cell
  identities nor effects are shuffled.
- Uniform: add 20 cells per candidate, using the same pilot coefficient.

Maps use NumPy's `default_rng(SeedSequence([2026121201, panel_index,
source_index, repeat]))`, calling `permutation` on the original count vector
128 times. Zero-based panel order: P1, P2. Zero-based source order: RPE1,
K562_essential, Jurkat, HepG2. Repeat indices are 0–31 in P1 and 0–63 in
P2. The scorer caches each candidate's possible prefix scores, then gathers
the score associated with the allocated depth. Eligibility and exact
fractional boundary ties are held fixed as rules for the two directions
of the 50 queries. Every prediction uses the same corresponding reference.

Let G, R and U denote guided, map-mean and uniform P@25. Each paired input
contributes the identity G − U = (G − R) + (R − U). P@25 values are
fractions. All differences, interval limits and Monte Carlo standard errors
with suffix `_pp` are in P@25 percentage points. The map mean is an
expectation under random reassignment conditional on the observed pilot
and depth profile. Its comparison with uniform depth measures the cost
or benefit of this particular random depth distribution.

## Uncertainty

Average within source, then give each source one-quarter weight. With one
NumPy generator seeded 2026121202, traverse panels then sources in the
order above. Within source draw 10,000 bootstrap samples of paired input
indices with replacement. Reuse each draw across all arms and contrasts.
For equal-source intervals average the four source estimates at each draw
and take the 2.5th and 97.5th percentiles. The intervals are conditional
on the maps, candidate and query sets, fixed cell pools, controls and
references; they do not measure between-study variation. Repeats are not
biological replicates.

The separate Monte Carlo error reflects the finite number of maps. For
each input, the estimated variance of the map mean is the sample variance
of 128 P@25 scores divided by 128. For source s with n_s inputs, sum these
variances and divide by n_s squared to obtain V_s. The equal-source Monte
Carlo standard error in percentage points is 100 × sqrt(sum_s V_s) / 4.
Both contrasts involving R share this Monte Carlo error with opposite
signs. Their sum does not depend on map simulation.

## Files and checks

- `assignment.csv`: source-specific and equal-source means, three paired
  contrasts, conditional 95% intervals and map Monte Carlo errors.
- `assignment_repeats.csv`: 384 paired inputs with individual point
  estimates, coefficient, hashes and Monte Carlo errors. `maps_sha256`
  hashes the full 128 × candidate matrix of **additional counts** using
  the original engine's shape, dtype and contiguous byte convention.
- `assignment_draws.csv`: 49,152 individual random-map scores. Join to
  the preceding file on panel, source and repeat. Draw indices start at 0.
- `assignment_checks.json`: seeds, order, sample sizes and verification
  summary. All 768 original guided and uniform arm allocations and prediction
  hashes must agree with the archive. In every panel–source combination
  the first random map of repeat 0 is also computed directly with variable
  candidate depths and the original engine's scorer. A score discrepancy
  of 1e-12 or greater stops the run.
