"""Pair retained policy outcomes and summarize directed program queries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PANELS = {
    "P1": (32, "independent_results_audit"),
    "P2": (64, "new_target_validation/original/audit"),
}
SCREENS = ["HepG2", "Jurkat", "K562_essential", "RPE1"]
PAIR = ["source", "repeat"]
CONTRASTS = [
    ("BA", "Uniform"), ("wM", "aI"), ("wM", "Uniform"), ("wM", "aM"),
    ("wM", "wI"), ("wI", "aI"), ("aM", "aI"), ("BA", "wM"),
    ("CF", "BA"), ("CF", "wM"), ("CF", "Uniform"),
]
ENDPOINTS = [("p25", "p_at_k", "pp", 100), ("response", "response_utility", "SD", 1)]
SEED = 2026121537
DRAWS = 10_000
TOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def paired_rows(source, panel, inputs):
    """Use the original CF and BA arms at the same budget and G final scoring."""
    n, folder = PANELS[panel]
    index = pd.MultiIndex.from_product([SCREENS, range(n)], names=PAIR)
    betas = inputs.pivot(index=PAIR, columns="allocation", values="beta").sort_index()
    require(betas.index.equals(index) and set(betas) == {"Uniform", "BA", "wI", "wM", "aI", "aM"},
            f"{panel}: incomplete profile records")
    require(betas.notna().all().all() and (betas.nunique(axis=1) == 1).all(),
            f"{panel}: inconsistent calibration within a pilot")
    archive = pd.read_csv(source / "fixed_target" / folder / "paired_contrasts.csv")
    direct = archive.loc[
        (archive.B_bar == 30) & (archive.B1 == 10) & (archive.K == 25) &
        (archive.target_type == "genes") & (archive.contrast == "adaptive_vs_uniform_G")
    ].rename(columns={"dataset": "source"})

    # Same repeat resamples for all methods, endpoints and screen omissions.
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(n, size=(DRAWS, n)) for _ in SCREENS]
    for metric, label, unit, scale in ENDPOINTS:
        x = inputs.pivot(index=PAIR, columns="allocation", values=metric).sort_index()
        y = direct[direct.metric == label].pivot(index=PAIR, columns="policy", values="value")
        y = y.sort_index()
        require(y.index.equals(index) and set(y) == {"BA", "CF"} and
                np.isfinite(y.values).all() and np.isfinite(x.values).all(),
                f"{panel}: incomplete {metric} pairs")
        # Reconstruct CF by adding back the identical uniform comparator,
        # after confirming the BA contrast at every paired pilot.
        np.testing.assert_allclose(x.BA - x.Uniform, y.BA, rtol=0, atol=2e-12)
        x["CF"] = x.Uniform + y.CF
        for a, b in CONTRASTS:
            delta = ((x[a] - x[b]) * scale).to_numpy().reshape(len(SCREENS), n)
            means = delta.mean(axis=1)
            boot = np.array([v[j].mean(axis=1) for v, j in zip(delta, draws)])
            for omitted in ["none", *SCREENS]:
                keep = np.array(SCREENS) != omitted
                vals = delta[keep]
                lo, hi = np.quantile(boot[keep].mean(axis=0), [0.025, 0.975])
                yield dict(panel=panel, metric=metric, unit=unit, contrast=f"{a}-{b}",
                           omitted=omitted, mean=means[keep].mean(), low=lo, high=hi,
                           positive=(vals > TOL).sum(), negative=(vals < -TOL).sum(),
                           zero=(np.abs(vals) <= TOL).sum(), **dict(zip(SCREENS, means)))


def policy_tables(source, profile):
    inputs = pd.read_csv(profile / "allocations.csv")
    require(len(inputs) == 2304, "Expected 384 paired pilots and six allocation priorities")
    rows = [row for key in PANELS for row in paired_rows(source, key, inputs[inputs.panel == key])]
    estimates = pd.DataFrame(rows)
    ref = pd.read_csv(profile / "paired.csv")
    check = estimates[estimates.omitted == "none"].merge(
        ref, on=["panel", "metric", "contrast"], validate="one_to_one")
    require(len(check) == len(ref) == 32, "Missing profile contrasts")
    np.testing.assert_allclose(check[["mean", "low", "high"]].values,
                               check[["point", "lo", "hi"]].values, rtol=0, atol=TOL)
    beta = inputs[inputs.allocation == "wM"].groupby(["panel", "source"]).beta
    counts = beta.agg(inputs="size", zero=lambda x: int((x == 0).sum()), mean="mean")
    return estimates, counts.reset_index()


def program_tables(source):
    """Compare six arms within each of the 72 directed sci-Plex3 tasks."""
    scores = pd.read_csv(source / "programs/method_list_scores.csv")
    keys = ["cell_line", "culture_fold", "program", "query_direction"]
    t = scores.pivot(index=keys, columns="arm", values="utility").sort_index()
    index = pd.MultiIndex.from_product([
        ["A549", "K562", "MCF7"], ["rep1_to_rep2", "rep2_to_rep1"],
        sorted(scores.program.unique()), [-1, 1]], names=keys)
    require(t.shape == (72, 6) and t.index.equals(index) and np.isfinite(t.values).all(),
            "Incomplete program, direction, cell-line or culture pairing")
    delta = pd.DataFrame({"workflow": t.raw_wM - t.ash_one,
                          "raw_G_minus_E": t.raw_wM - t.raw_w0,
                          "ASH_G_minus_E": t.ash_wM - t.ash_w0})
    delta["interaction"] = delta.ASH_G_minus_E - delta.raw_G_minus_E
    directions = delta.groupby(["program", "query_direction"]).mean().reset_index()
    folds = delta.groupby(["cell_line", "culture_fold"]).mean().reset_index()
    path = source / "programs/exploratory_external_summary.json"
    stats = json.loads(path.read_text(encoding="utf-8"))["diagnostics"]
    for kind in ["signal", "noise"]:
        fractions = []
        for row in folds.itertuples():
            key = f"{row.cell_line}__{row.culture_fold}"
            x = stats[key][f"mean_{kind}_fractions"]
            require(len(x) == 6 and np.isclose(sum(x), 1.0), f"{key}: invalid {kind} fractions")
            fractions.append(100 * sum(x[:5]))
        folds[f"{kind}_pct"] = fractions
    return directions, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_data", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the four output tables")
    parser.add_argument("--profile", type=Path, help="Use a recomputed profile results directory")
    args = parser.parse_args()
    source = args.source_data.resolve()
    profile = args.profile or source / "decision_study/profile/results"
    require(not args.output.exists(), "Choose a new output directory")
    paired, beta = policy_tables(source, profile)
    directions, folds = program_tables(source)
    args.output.mkdir(parents=True)
    for name, tab in [("paired_and_leave_one_screen_out", paired), ("pilot_coefficients", beta),
                      ("program_by_direction", directions), ("program_by_culture", folds)]:
        tab.to_csv(args.output / f"{name}.csv", index=False, float_format="%.12g")
    print("Verified 32 profile contrasts and intervals; summarized 384 pilots and 72 program tasks.")


if __name__ == "__main__":
    main()
