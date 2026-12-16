"""Rebuild the manuscript's selection contrasts from archived or replayed tables.

From the directory containing Data_S1 and Data_S2:
    python -B Data_S1/selection_evidence.py
    python -B Data_S1/selection_evidence.py ../results
The optional directory must contain the joint replay's mechanism/ and depth/.
The 14-setting comparison always uses the archived single-stage tables.
Only the Python standard library is needed to read existing tables.
"""
from pathlib import Path
from statistics import fmean
from math import isclose
import argparse
import csv
import json


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def single(data, **where):
    (value,) = [r for r in data if all(r[k] == v for k, v in where.items())]
    return value


def agree(a, b):
    if not isclose(a, b, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Paired summaries disagree: {a} vs {b}")


def matched_settings(source):
    """Compare two distinct contrasts, joined by setting rather than row order."""
    geometry = rows(source / "figures/design_geometry.csv")
    attenuation = rows(source / "si/design_attenuation.csv")
    readout = [r for r in rows(source / "figures/design.csv") if r["quantity"] == "coordinate"]
    expected = {"E4 D3 responsive": "T cells", "E4 D3 terciles": "T cells",
                "D1 responsive": "T cells", "D1 terciles": "T cells",
                "E5 KOLF responsive": "KOLF", "E1 Replogle": "Replogle", "E3 Orion": "Orion"}
    if not len(geometry) == len(attenuation) == len(readout) == 14:
        raise ValueError("Expected 14 settings in each design table")
    settings = {}
    for panel, cohort in expected.items():
        for cells in (20, 100 if cohort == "Orion" else 50):
            key = f"{panel} {cells}"
            label = key + (" (corrected)" if panel.startswith("D1 ") else "")
            g = single(geometry, setting=key, source_setting=label, contrast="W1 - w0y")
            a = single(attenuation, setting=key, source=cohort)
            c = single(readout, setting=key)
            agree(float(a["fixed_weight_coordinate_cost"]), float(c["point"]))
            if not (float(g["point"]) > 0 and float(c["point"]) > 0):
                raise ValueError(f"Unexpected direction of contrast in {key}")
            settings[label] = {"source": cohort, "raw_G_minus_E_pp": 100 * float(g["point"]),
                               "G_original_minus_compressed_pp": 100 * float(c["point"])}

    def intervals(data):
        # Replogle 20 has a lower endpoint of 8.3e-19, a numerical zero.
        lower = [float(r["lower_95"]) for r in data]
        if not all(float(r["upper_95"]) > 0 for r in data):
            raise ValueError("Expected positive upper endpoints")
        return {"above_zero": sum(x > 1e-12 for x in lower),
                "touch_zero": sum(abs(x) <= 1e-12 for x in lower),
                "span_zero": sum(x < -1e-12 for x in lower)}

    return {"source_counts": {s: sum(r["source"] == s for r in settings.values())
                              for s in sorted(set(expected.values()))},
            "both_point_contrasts_positive": len(settings),
            "raw_G_minus_E_intervals": intervals(geometry),
            "G_original_minus_compressed_intervals": intervals(readout),
            "settings": settings}


def control_directions(mechanism):
    axes = rows(mechanism / "same_axis.csv")
    signs = single(rows(mechanism / "weight_signs.csv"), cohort="rest")
    # Each D4 resting-cell list retains its original denominator. The subset
    # need not gain and lose the same number of positions.
    results = {"candidate_input_pairs": int(signs["n"]),
               "nonzero_changes_in_same_direction": int(signs["same"])}
    for change, label in [("B-E", "alone"), ("AB-A", "after_PC1_2")]:
        group = single(axes, cohort="rest", change=change, component="shift_same_sign")
        full = single(axes, cohort="rest", change=change, component="all")
        for row in (group, full):
            agree(100 * (float(row["hit_in"]) - float(row["hit_out"])) / (5 * 2 * 300 * 25),
                  float(row["dp_pp"]))
        results[label] = {"same_sign_contribution_pp": float(group["dp_pp"]),
                          "full_contrast_pp": float(full["dp_pp"])}
    results["interaction_pp"] = results["after_PC1_2"]["full_contrast_pp"] - results["alone"]["full_contrast_pp"]
    return results


def program_contrasts(mechanism):
    lists = rows(mechanism / "all_lists.csv")
    swaps = rows(mechanism / "swaps_by_program.csv")
    data = [r for r in lists
            if r["benchmark"] == "sci-Plex3" and r["readout"] == "raw"]
    if len(data) != 72 or len({(r["program"],r["input"],r["direction"]) for r in data}) != 72:
        raise ValueError("Expected 72 distinct directed compound lists")
    def contrast(records, baseline):
        return fmean(float(r["U_G"]) - float(r[baseline]) for r in records)
    programs = {"IFNg": "HALLMARK_INTERFERON_GAMMA_RESPONSE",
                "E2F": "HALLMARK_E2F_TARGETS", "G2M": "HALLMARK_G2M_CHECKPOINT"}
    gene_set = programs["IFNg"]
    subset = [r for r in data if r["program"] == gene_set]
    swap = single(swaps, benchmark="sci-Plex3",
                  readout="raw", program=gene_set, direction="pooled")
    if len(subset) != 12:
        raise ValueError("Expected 12 IFN-gamma lists")
    agree(contrast(subset, "U_E"), (float(swap["in_mean"]) - float(swap["out_mean"])) *
          float(swap["mass"]) / (10 * len(subset)))
    overall = {"directed_lists": len(data), "workflow_minus_native_ASH_SD": contrast(data, "U_nativeASH"),
               "raw_geometry_minus_Euclidean_SD": contrast(data, "U_E"),
               "post_hoc_IFNg_raw_geometry_minus_Euclidean_SD": contrast(subset, "U_E")}
    # Table S2h: equal weight per input within direction. Cross-check each
    # difference using the entering and displaced responses on that same task.
    directional = {}
    for benchmark, n in (("D3", 3), ("sci-Plex3", 6)):
        inputs = sorted({r["input"] for r in lists if r["benchmark"] == benchmark})
        if len(inputs) != n:
            raise ValueError(f"Expected {n} inputs for {benchmark}")
        for name, program in programs.items():
            for readout in ("raw", "ASH"):
                values = directional[f"{benchmark}/{name}/{readout}"] = {}
                for direction in ("up", "down"):
                    keys = dict(benchmark=benchmark, program=program, readout=readout, direction=direction)
                    records = [single(lists, input=i, **keys) for i in inputs]
                    value = contrast(records, "U_E")
                    row = single(swaps, **keys)
                    agree(int(row["lists"]), n)
                    agree(value, float(row["mass"]) * (float(row["in_mean"]) - float(row["out_mean"])) / (10 * n))
                    values[direction] = value
    return {"sci_Plex3": overall, "directional_geometry_minus_Euclidean_SD": directional}


def seat_changes(depth, data, contrasts):
    """Net places can change within a depth group; only the full list balances."""
    groups = rows(depth / "groups_mean.csv")
    codes = {"unweighted": "raw", "Euclidean": "euclid", "geometry": "geometry"}
    result = {}
    for panel in ("P1", "P2"):
        for score, (high, low) in contrasts.items():
            values = result[f"{panel}/{score}"] = {}
            for group in ("less", "equal", "more"):
                row = single(groups, panel=panel, score=codes[score], group=group)
                net = float(row["in"]) - float(row["out"])
                pp = 100 * (float(row["in_hits"]) - float(row["out_hits"])) / 25
                agree(net, float(row["net_seats"]))
                agree(pp, float(row["delta_pp"]))
                values[group] = {"net_places_per_list": net, "contribution_pp": pp}
            agree(sum(v["net_places_per_list"] for v in values.values()), 0)
            full = single(data, panel=panel, metric="pp", contrast=high + "-" + low)
            agree(sum(v["contribution_pp"] for v in values.values()), float(full["avg"]))
    return result


def fixed_recipients(depth):
    # Depth-module codes E and F denote even and fractional additions.
    # They are not the letters used for the allocation-by-scoring factorial.
    data = rows(depth / "summary.csv")
    contrasts = {"unweighted": ("rawF", "rawE"), "Euclidean": ("euclidF", "euclidE"),
                 "geometry": ("FF", "EE")}
    by_setting = {}
    for panel in ("P1", "P2"):
        for source in ("RPE1", "K562_essential", "Jurkat", "HepG2"):
            values = by_setting[panel + "/" + source] = {}
            for score, (high, low) in contrasts.items():
                def get(key):
                    return float(single(data, panel=panel, metric="pp", contrast=key)[source])
                value = get(high + "-" + low)
                agree(value, get(high) - get(low))
                values[score] = value
    return {"screen_panel_means_pp": by_setting,
            "by_change_in_assigned_cells": seat_changes(depth, data, contrasts),
            "positive_means": {k: sum(v[k] > 0 for v in by_setting.values()) for k in contrasts},
            "negative_means": {k: sum(v[k] < 0 for v in by_setting.values()) for k in contrasts},
            "unit": "P@25 percentage points, priority minus even depth; the two panels share four screens"}


def summarize(replay=None):
    source = Path(__file__).resolve().parent / "source_data"
    mechanism = replay / "mechanism" if replay else source / "mechanism/results"
    depth = replay / "depth" if replay else source / "depth/reference"
    return {"single_stage_settings": matched_settings(source),
            "D4_rest_PC3_5": control_directions(mechanism), **program_contrasts(mechanism),
            "depth_at_45_percent_BA_recipients": fixed_recipients(depth)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", nargs="?", type=Path)
    print(json.dumps(summarize(parser.parse_args().replay), indent=2))

