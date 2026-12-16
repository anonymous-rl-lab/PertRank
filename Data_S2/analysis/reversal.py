"""Reproduce full-list contributions for the fixed gene panels at a mean of 30 cells.

Usage: python analysis/reversal.py RESTORED_ROOT OUTDIR
Run after fixed_seats.py has produced OUTDIR/fixed_seats_repeats.csv.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


PANELS = {"P1": "independent_results_audit", "P2": "new_target_validation/original/audit"}
SOURCES = ["ALL", "RPE1", "HepG2", "Jurkat", "K562_essential"]
LABELS = {"interaction": "interaction", "allocation_at_E": "GE-EE", "allocation_at_G": "GG-EG"}
GROUPS = ["changed", "same", "all", "more", "less"]
STATS = ["mean_pp", "lower95_pp", "upper95_pp"]
DRAWS = 10_000
SEED = 2026121101


def sample_matrix(inputs, name, n):
    t = inputs.loc[inputs.contrast.eq(name)].pivot(index="repeat", columns="group", values="delta_pp")
    if set(t.index) != set(range(n)):
        raise ValueError("Expected every archived repeat exactly once per group")
    # The two changed-count components are added within repeat, prior to
    # resampling. Each component uses the same denominator of 25 positions.
    t["changed"] = t["more"] + t["less"]
    t = t.loc[range(n), GROUPS]
    if not np.isfinite(t.values).all():
        raise ValueError("Missing or non-finite group contribution")
    np.testing.assert_allclose(t.changed + t.same, t["all"], atol=1e-11, rtol=0)
    return t.to_numpy()


def main(root, out):
    inputs = pd.read_csv(out / "fixed_seats_repeats.csv")
    records, errors = [], []

    def collect(panel, source, name, estimate, samples, ref):
        np.testing.assert_allclose(samples[:, 0] + samples[:, 1], samples[:, 2], atol=1e-11, rtol=0)
        result = np.vstack([estimate, np.quantile(samples, [.025, .975], axis=0)]).T
        expected = np.array([ref.mean_percentage_points, ref.ci95_low_percentage_points,
                             ref.ci95_high_percentage_points])
        np.testing.assert_allclose(result[2], expected, atol=1e-10, rtol=0)
        errors.append(float(abs(result[2] - expected).max()))
        for group, values in zip(GROUPS, result):
            records.append([panel, source, name, group, *values])

    for panel, folder in PANELS.items():
        rng = np.random.default_rng(SEED)
        order = pd.read_csv(root / folder / "paired_by_source_bootstrap.csv")
        totals = pd.read_csv(root / folder / "paired_equal_source_bootstrap.csv")
        pooled = {label: [] for label in LABELS}
        for row in order.itertuples(index=False):
            n = int(row.n_repeats)
            # The original stream advances for every row, including unused
            # budgets, policies, metrics and programs. Restart only by panel.
            indices = rng.integers(0, n, size=(DRAWS, n))
            if (row.target_type, row.B_bar, row.policy, row.metric) != ("genes", 30, "BA", "p_at_k"):
                continue
            if row.contrast not in LABELS:
                continue
            name = LABELS[row.contrast]
            block = inputs.loc[(inputs.panel == panel) & (inputs.source == row.dataset)]
            if name == "interaction":
                x = sample_matrix(block, "GG-EG", n) - sample_matrix(block, "GE-EE", n)
            else:
                x = sample_matrix(block, name, n)
            estimate = x.mean(axis=0)
            samples = x[indices].mean(axis=1)
            collect(panel, row.dataset, name, estimate, samples, row)
            pooled[row.contrast].append((estimate, samples))
        for label, pairs in pooled.items():
            total = totals.loc[(totals.target_type == "genes") & (totals.B_bar == 30) &
                               (totals.policy == "BA") & (totals.metric == "p_at_k") &
                               (totals.contrast == label)]
            if len(total) != 1 or len(pairs) != 4:
                raise ValueError("Unexpected contrast count")
            estimate = np.mean([x[0] for x in pairs], axis=0)
            samples = np.mean([x[1] for x in pairs], axis=0)
            collect(panel, "ALL", LABELS[label], estimate, samples, total.iloc[0])
    keys = ["panel", "source", "contrast", "group"]
    results = pd.DataFrame(records, columns=keys + STATS).set_index(keys, verify_integrity=True)
    order = pd.MultiIndex.from_product([PANELS, SOURCES, list(LABELS.values()), GROUPS], names=keys)
    if len(results) != len(order) or len(order.difference(results.index)):
        raise ValueError("Unexpected panel/source/contrast/group combinations")
    results.loc[order].to_csv(out / "reversal.csv", float_format="%.12g")
    print(f"{len(results)} rows; {len(errors)} full-list checks, maximum error {max(errors):.3g} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    main(args.root, args.outdir)
