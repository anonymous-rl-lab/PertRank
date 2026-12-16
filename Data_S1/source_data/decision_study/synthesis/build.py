"""Paired analyses from retained arm scores, membership contrasts and input replays."""
from pathlib import Path
import argparse
from collections import defaultdict
import json

import numpy as np
import pandas as pd

DRAWS = 10_000
N_INPUTS = {"P1": 32, "P2": 64}
SOURCES = ["HepG2", "Jurkat", "K562_essential", "RPE1"]


def check(actual, expected):
    # CSV snapshots differ in their last decimal places.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False)


def validate_grid(frame, sizes):
    if (not frame.index.is_unique or not np.isfinite(frame.to_numpy()).all()
            or tuple(frame.index.to_frame(index=False).nunique()) != sizes
            or len(frame) != np.prod(sizes)):
        raise ValueError("Incomplete or duplicate task grid")


def programs(pr):
    """Form the within-task interactions before removing entire programs or cell lines."""
    d3 = pd.read_csv(pr / "exploratory_d3_tables/replacement_lists.csv").pivot(
        index=["program", "input_id", "direction"], columns="contrast", values="delta_utility")
    validate_grid(d3, (6, 3, 2))
    # Difference of two contrasts with the same first arm: that arm cancels.
    t = pd.DataFrame({"raw_g_e": d3.raw_old_geometry, "ash_g_e": d3.ash_old_geometry,
                      "application": d3.raw_signed_minus_native_ASH - d3.raw_signed_minus_wM})
    d = pd.read_csv(pr / "d3_tables/interaction/candidate_contributions.csv")
    k = ["program", "input", "direction"]
    check(d.groupby(k).four_list_membership_coefficient.sum(), 0)
    # Candidate records are sparse; a list with no nonzero coefficients contributes zero.
    d["contribution"] = d.four_list_membership_coefficient * d.directed_reference_effect / 10
    check(d.contribution, d.list_utility_contribution)
    by_list = d.groupby(k).contribution.sum()
    if not by_list.index.isin(t.index).all():
        raise ValueError("Unexpected D3 list")
    t["interaction"] = by_list.reindex(t.index, fill_value=0)
    check(t.interaction, t.ash_g_e - t.raw_g_e)
    archive = json.loads((pr / "d3_interaction_summary.json").read_text())
    ref = pd.read_csv(pr / "d3_tables/interaction/program_interactions.csv").set_index("program")
    mechanism = json.loads((pr / "d3_mechanism_summary.json").read_text())
    names = [r["program"] for r in mechanism["contrasts"]["original_geometry"]["per_program"]]
    g = mechanism["groups"]
    def means(arm):
        return np.asarray(g["factorial_" + arm]["per_program_utility"])
    check(means("raw_wM") - means("raw_w0"), ref.loc[names, "raw_geometry"])
    check(t.groupby(level=0).application.mean().loc[names], means("raw_wM") - means("ash_none"))

    s = pd.read_csv(pr / "method_list_scores.csv").pivot(
        index=["program", "cell_line", "culture_fold", "query_direction"],
        columns="arm", values="utility")
    validate_grid(s, (6, 3, 2, 2))
    if set(names) != set(s.index.get_level_values("program")) or s.shape[1] != 6:
        raise ValueError("Expected six shared programs and six arms")
    drug = pd.DataFrame({"raw_g_e": s.raw_wM - s.raw_w0, "ash_g_e": s.ash_wM - s.ash_w0,
                         "application": s.raw_wM - s.ash_one})
    drug["interaction"] = drug.ash_g_e - drug.raw_g_e
    external = json.loads((pr / "external_summary.json").read_text())["contrasts"]
    keys = {"raw_g_e": "geometry_on_raw_readout", "ash_g_e": "geometry_on_ASH_readout",
            "application": "application_raw_PertRank_minus_native_ASH",
            "interaction": "readout_by_geometry_interaction"}
    rows = []
    for task, data in [("D3", t), ("sci-Plex3", drug)]:
        subsets = [("overall", "all", data)]
        for axis in (["program"] if task == "D3" else ["program", "cell_line"]):
            levels = data.index.get_level_values(axis)
            for name in levels.unique():
                subsets.append(("by_" + axis, name, data[levels == name]))
                subsets.append(("leave_one_" + axis + "_out", name, data[levels != name]))
        for group, name, sub in subsets:
            m = sub.mean()
            if task == "D3":
                if group == "by_program":
                    check(m[["raw_g_e", "ash_g_e", "interaction"]],
                          ref.loc[name, ["raw_geometry", "ash_geometry", "interaction"]])
                else:
                    z = archive if group == "overall" else archive["delete_one_program"][name]
                    check(m.interaction, z["interaction"])
            else:
                for col, key in keys.items():
                    summary = external[key]["utility"][group]
                    check(m[col], (summary if group == "overall" else summary[name])["estimate"])
            rows.append(dict(task=task, scope=group, group=name, n_lists=len(sub), **m.to_dict()))
    return pd.DataFrame(rows)


def interval(v):
    """Element zero is the point estimate, followed by paired bootstrap means."""
    return np.r_[v[0], np.quantile(v[1:], [.025, .975])]


def fixed_panels(source):
    """Compute within-input contrasts before averaging over repeats and sources."""
    s2 = source.parent.parent / "Data_S2"
    panels = [("P1", "baseline_confirmation", "independent_results_audit"),
              ("P2", "new_target_validation/original", "new_target_validation/original/audit")]
    rows = []
    for panel, original, folder in panels:
        audit = source / "fixed_target" / folder
        by_source = pd.read_csv(audit / "paired_by_source_bootstrap.csv")
        keys = ["policy", "metric", "contrast"]
        means = pd.read_csv(audit / "paired_equal_source_bootstrap.csv").query(
            "target_type == 'genes' and B_bar == 30 and K == 25").set_index(keys)
        paired = pd.read_csv(audit / "paired_contrasts.csv").query(
            "target_type == 'genes' and B_bar == 30 and K == 25").set_index(
                ["dataset", *keys, "repeat"]).value.sort_index()
        inputs = {}
        for src in SOURCES:
            raw = pd.read_csv(s2 / original / (src + "__genes__b30/results.csv"))
            if not ((raw.dataset == src) & (raw.K == 25) & (raw.B_bar == 30) &
                    (raw.B1 == 10) & (raw.target_type == "genes")).all():
                raise ValueError("Mismatched arm record")
            if (raw.groupby("repeat").sample_hash.nunique() != 1).any():
                raise ValueError("Sampling order differs within input")
            inputs[src] = raw.pivot(index="repeat", columns="method",
                                    values=["p_at_k", "response_utility"]).sort_index()
        def add(src, key, v, expected):
            policy, metric, comparison = key
            stats = interval(v)
            check(stats, [expected["mean"], expected["ci95_low"], expected["ci95_high"]])
            rows.append(dict(panel=panel, source=src, policy=policy, metric=metric,
                             unit="fraction" if metric == "p_at_k" else "control_SD",
                             contrast=comparison, estimate=stats[0], low95=stats[1], high95=stats[2]))

        # The archived random stream advances for every row, including unused budgets.
        rng = np.random.default_rng(2026121101)
        draws = defaultdict(list)
        for r in by_source.itertuples(index=False):
            n = r.n_repeats
            idx = rng.integers(0, n, size=(DRAWS, n))
            if ((r.target_type, r.B_bar, r.K) != ("genes", 30, 25) or r.policy not in ("BA", "CF")
                or r.contrast not in ("adaptive_vs_uniform_G", "total_geometry")):
                continue
            key = (r.policy, r.metric, r.contrast)
            mat = inputs[r.dataset][r.metric]
            check(mat.index, np.arange(N_INPUTS[panel]))
            comp = "Unif_PR_samepilot" if r.contrast == "adaptive_vs_uniform_G" else r.policy+"_EuclA_EuclS"
            d = (mat[r.policy+"_GeomA_GeomS"] - mat[comp]).to_numpy()
            check(d, paired.loc[(r.dataset, *key)].to_numpy())
            v = np.r_[d.mean(), d[idx].mean(axis=1)]
            draws[key].append(v)
            add(r.dataset, key, v, r._asdict())
        for key, values in draws.items():
            if len(values) != len(SOURCES):
                raise ValueError("Missing screen")
            add("ALL", key, np.mean(values, axis=0), means.loc[key])
    if len(rows) != 80:
        raise ValueError("Incomplete two-panel factorial contrasts")
    return pd.DataFrame(rows)

def widths(folder):
    records = pd.read_csv(folder / "inputs.csv")
    old = pd.read_csv(folder / "contrasts.csv").set_index(["panel", "width", "arm"])
    rng = np.random.default_rng(2026121536)
    rows = []
    for panel, p in records.groupby("panel"):
        draws = {}
        for src, x in p.groupby("source"):
            m = x.pivot(index="repeat", columns=["width", "arm"], values="p25").sort_index(axis=1)
            n = N_INPUTS[panel]
            check(m.index, np.arange(n))
            if m.shape[1] != 24 or not np.isfinite(m.values).all():
                raise ValueError("Missing paired policy or width")
            w = rng.multinomial(n, np.ones(n)/n, size=DRAWS)
            draws[src] = np.vstack((m.mean().values, w @ m.values / n))
        if sorted(draws) != SOURCES:
            raise ValueError("Unexpected source set")
        draws["without_HepG2"] = np.mean([draws[k] for k in SOURCES if k != "HepG2"], axis=0)
        draws["ALL"] = np.mean([draws[k] for k in SOURCES], axis=0)
        for source, vals in draws.items():
            by = dict(zip(m.columns, vals.T))
            for q in (1, 5, 50):
                for arm1, arm0 in [("BA", "Reliability"), ("BA", "No-position"),
                                  ("No-position", "Reliability"), ("BA", "No-proximity")]:
                    a, b = by[q, arm1], by[q, arm0]
                    est, lo, hi = interval(100*(a-b))
                    if source == "ALL" and arm1 == "BA":
                        check([est, lo, hi], old.loc[(panel,q,arm0),["delta_pp","low_pp","high_pp"]])
                    rows.append(dict(panel=panel, source=source, width=q,
                                     arm1=arm1, arm0=arm0, arm1_p25=a[0], arm0_p25=b[0],
                                     delta_pp=est, low95_pp=lo, high95_pp=hi))
    if len(rows) != 144:
        raise ValueError("Incomplete width comparisons")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.source_data.resolve()
    tables = {"programs": programs(root/"programs"),
              "fixed_panels": fixed_panels(root),
              "widths": widths(root/"decision_study/allocation/results")}
    args.output.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        table.to_csv(args.output / (key+".csv"), index=False, float_format="%.12g", lineterminator="\n")
        print(f"Verified {key}: {len(table)} rows")


if __name__ == "__main__":
    main()
