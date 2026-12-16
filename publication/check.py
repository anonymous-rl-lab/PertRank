"""Compare release evidence with the published PRW manuscript and supplement."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import fmean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PANELS = ("P1", "P2")
SCREENS = ("HepG2", "Jurkat", "K562_essential", "RPE1")
PROGRAMS = tuple("HALLMARK_" + p for p in (
    "INTERFERON_GAMMA_RESPONSE", "TNFA_SIGNALING_VIA_NFKB", "IL2_STAT5_SIGNALING",
    "E2F_TARGETS", "G2M_CHECKPOINT", "OXIDATIVE_PHOSPHORYLATION"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


class SourceTables:
    def __init__(self, root):
        self.root = root

    @lru_cache(maxsize=None)
    def rows(self, name):
        with (self.root / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def one(self, name, **keys):
        matches = [row for row in self.rows(name) if all(row[k] == str(v) for k, v in keys.items())]
        require(len(matches) == 1, f"{name} {keys}: expected one row, found {len(matches)}")
        return matches[0]


def values(row, fields):
    return [float(row[f]) for f in fields.split()]


def source_rows(data):
    """Full-precision source rows, in the article's table and arm order."""
    tables = defaultdict(list)
    def add(table, vals):
        tables[table].append(vals)

    for contrast in ("PC1-E", "PC12-E", "PC345-E", "G-E", "PC12-PC345", "G-PC12", "G-PC12-PC345+E"):
        row = []
        for source in ("D4", "ExtMean"):
            record = data.one("mechanism/results/contrasts_main_bootstrap.csv", source=source, contrast=contrast)
            row.extend(values(record, "delta_pp lo hi"))
        add("S1a", row)

    mix = "v35/native_baselines/mixscale_sensitivity/"
    for method in ("Unweighted", "Euclidean", "PertRank", "Mixscale_beta_weight", "Mixscale_native_signed_z", "Mixscale_native_log2FC"):
        row = values(data.one(mix + "method_scores.csv", method=method), "mean_P_at_25")
        if method != "PertRank":
            comparison = data.one(mix + "paired_contrasts.csv", contrast="PertRank - " + method)
            row.extend(values(comparison, "difference_P_at_25 conditional_ci95_low conditional_ci95_high"))
        add("S1b", row)

    for donor in ("D1", "D2", "D3"):
        row = []
        for method in ("raw", "Euclidean", "PertRank", "FR", "FR_x_Euclidean", "FR_x_PertRank", "ASH", "rvalues"):
            record = data.one("rvalues/method_scores.csv", task=f"External_{donor}_Rest", method=method)
            row.append(float(record["precision"]))
        add("S1d", row)

    for target in ("STAT1", "IRF9", "EGR3", "ZNF217"):
        source = "figures_shared/Figure_3ABC_candidates.csv"
        e, g = (data.one(source, target=target, arm=arm) for arm in ("E", "G"))
        add("S2a", values(e, "raw_effect weight") + values(g, "weight") +
            values(e, "rank") + values(g, "rank") + values(e, "reference_effect reference_rank"))

    for arm in ("raw_one", "raw_w0", "raw_wM", "ash_one", "ash_w0", "ash_wM"):
        record = data.one("programs/external_method_scores.csv", arm=arm)
        add("S2d", values(record, "utility utility_conditional_low utility_conditional_high"))

    for program in PROGRAMS:
        row = []
        for direction in ("1", "-1"):
            record = data.one("decision_study/extensions/results/program_by_direction.csv", program=program, query_direction=direction)
            row.append(float(record["workflow"]))
        add("S2g", row + [fmean(row)])
        row = []
        for benchmark in ("D3", "sci-Plex3"):
            for readout in ("raw", "ASH"):
                for direction in ("up", "down"):
                    record = data.one("mechanism/results/program_direction.csv", program=program,
                                      benchmark=benchmark, readout=readout, direction=direction)
                    row.append(float(record["G_minus_E"]))
        add("S2h", row)
    add("S2g", [fmean(x) for x in zip(*tables["S2g"])])

    for benchmark in ("D3", "sci-Plex3"):
        for readout in ("raw", "ASH"):
            record = data.one("mechanism/results/overall.csv", benchmark=benchmark, readout=readout)
            scaled = data.one("mechanism/results/unit_panel_probe_summary.csv", benchmark=benchmark,
                              readout=readout, variant="IFNG_unit_x4")
            add("S2i", values(record, "G_minus_E gate_minus_E") + values(scaled, "gate_minus_E"))

    def budget_row(panel, budget, contrast, policy):
        prefix = "independent_results_audit" if panel == 1 else "new_target_validation/original/audit"
        return data.one(f"fixed_target/{prefix}/paired_equal_source_bootstrap.csv", target_type="genes",
                        metric="p_at_k", B_bar=budget, contrast=contrast, policy=policy)

    fields = "mean_percentage_points ci95_low_percentage_points ci95_high_percentage_points"
    for panel, budget, pilot in ((1, 20, 8), (1, 25, 10), (1, 30, 10), (2, 30, 10)):
        row = [panel, budget, pilot]
        for policy in ("BA", "CF"):
            row.extend(values(budget_row(panel, budget, "adaptive_vs_uniform_G", policy), fields))
        add("S3", row)
    for contrast in ("total_geometry", "allocation_at_E", "allocation_at_G", "score_at_E", "score_at_G", "interaction"):
        row = []
        for panel in (1, 2):
            row.extend(values(budget_row(panel, 30, contrast, "BA"), fields))
        add("S3", row)

    for group in ("changed", "same", "all"):
        row = []
        for panel in PANELS:
            record = data.one("fixed_seats/reversal.csv", panel=panel, group=group, source="ALL", contrast="interaction")
            row.extend(values(record, "mean_pp lower95_pp upper95_pp"))
        add("S4a", row)

    for panel in PANELS:
        for contrast in ("rawF-rawE", "euclidF-euclidE", "FF-EE", "X_weight", "X_geometry"):
            row = [int(panel[1])]
            for metric in ("pp", "SD"):
                record = data.one("depth/reference/summary.csv", panel=panel, metric=metric, contrast=contrast)
                row.extend(values(record, "avg lo hi"))
            add("S4h", row)

    for budget in (20, 25):
        for width in (35, 40, 45):
            row = [budget, width]
            for metric in ("pp", "SD"):
                for arm in ("raw", "euc", "delta"):
                    rec = data.one("depth/reference/eight_settings.csv", panel="P1", B=budget, width=width, contrast=f"{arm}_{metric}")
                    row.append(float(rec["mean"]))
            add("S4i", row)

    recovery = data.rows("v35/capture/full/all_repeats.csv")
    require(len(recovery) == 384, "Expected 384 pilot inputs for abundance recovery")
    for metric, first, second in (
        ("workflow_pp", "recovery_GG", "recovery_UniformG"),
        ("geometry_pp", "recovery_GG", "recovery_EE"),
        ("allocation_given_E_pp", "recovery_GE", "recovery_EE"),
        ("allocation_given_G_pp", "recovery_GG", "recovery_EG"),
        ("GG_change_pp", "recovery_GG", "ideal_GG"),
        ("uniform_change_pp", "recovery_UniformG", "ideal_UniformG"),
    ):
        row = []
        for panel in PANELS:
            by_screen = defaultdict(list)
            for rec in recovery:
                if rec["panel"] == panel:
                    by_screen[rec["source"]].append(100 * (float(rec[first + "_p25"]) - float(rec[second + "_p25"])))
            require(set(by_screen) == set(SCREENS), "Recovery screen coverage")
            require(all(len(rs) == (32 if panel == "P1" else 64) for rs in by_screen.values()), "Recovery input count")
            estimate = fmean(fmean(rs) for rs in by_screen.values())
            summary = data.one("v35/capture/full/summary.csv", panel=panel, source="ALL")
            require(abs(estimate-float(summary[metric])) < 1e-8, f"Recovery mean {panel} {metric}")
            row.extend([estimate, float(summary[metric + "_lower95"]), float(summary[metric + "_upper95"])])
        add("S5a", row)

    for excluded in SCREENS:
        row = []
        for metric in ("workflow_pp", "geometry_pp"):
            for panel in PANELS:
                summaries = [data.one("v35/capture/full/summary.csv", panel=panel, source=s) for s in SCREENS if s != excluded]
                row.append(fmean(float(r[metric]) for r in summaries))
        add("S5b", row)
    rv = "v35/native_baselines/rvalues_comparison/"
    for task in ("D4_Rest", "D4_Stim8hr", "External_D3_Rest", "External_D1_Rest", "External_D2_Rest"):
        scores = [data.one(rv + "method_scores.csv", task=task, method=method)
                  for method in ("rvalues_conjugate", "rvalues_nonparametric", "PertRank")]
        contrast = data.one(rv + "paired_contrasts.csv", task=task, contrast="PertRank - rvalues_nonparametric")
        require(all(r["scope"] == contrast["scope"] for r in scores), f"Table S1c {task} matched query scope")
        add("S1c", values(scores[0], "evaluated_queries original_queries") + [float(r["P_at_K"]) for r in scores] +
            values(contrast, "difference_P_at_K conditional_ci95_low conditional_ci95_high"))

    for cohort, prior in (("rest", "TF"), ("stim", "TF"), ("stim", "TF_chip"), ("External", "TF"), ("External", "TF_chip")):
        record = data.one("mechanism/results/support.csv", arm="AB", cohort=cohort, prior=prior)
        add("S2b", values(record, "anno_in anno_out both_in both_out both_pp hit_pp"))
    for prior in ("tf_all", "tf", "chip", "both", "chip_new"):
        record = data.one("mechanism/results/degree_null.csv", stream="degree5000", prior=prior, panel="D1+D2+D3", source="Combined")
        add("S2c", values(record, "observed_pp null_mean_pp excess_pp p_two_sided"))
    for task in ("D3", "sci-Plex3"):
        raw, ash = (data.one("decision_study/checks/results/readout_swaps.csv", task=task, readout=ro) for ro in ("raw", "ash"))
        symmetric = data.one("decision_study/checks/results/symmetric_accounting.csv", task=task)
        add("S2e", [float(x[col]) for col in ("mean_replaced_slots", "pooled_in_minus_out") for x in (raw, ash)] +
            values(symmetric, "interaction mass_term quality_term"))
    for program in sorted(PROGRAMS):
        d3, drug = (data.one("decision_study/synthesis/results/programs.csv", task=t,
                            scope="leave_one_program_out", group=program) for t in ("D3", "sci-Plex3"))
        add("S2f", values(d3, "interaction") + values(drug, "interaction application"))

    for panel in PANELS:
        for arm in ("Uniform", "Random", "Magnitude", "Uncertainty", "Reliability", "No-position", "No-proximity", "BA"):
            key = {"panel":panel, "width":"50", "arm":arm}
            score = data.one("decision_study/allocation/results/scores.csv", **key)
            row = [int(panel[1])] if arm == "Uniform" else []
            row.append(100 * float(score["mean_p25"]))
            if arm != "BA":
                contrast = data.one("decision_study/allocation/results/contrasts.csv", **key)
                row.extend(values(contrast, "delta_pp low_pp high_pp slots_per25"))
            add("S4b", row)

    for contrast, sources in (("adaptive_vs_uniform_G", (*SCREENS, "ALL")), ("total_geometry", ("ALL",))):
        for source in sources:
            row = []
            for panel in PANELS:
                rec = data.one("decision_study/synthesis/results/fixed_panels.csv", panel=panel, source=source,
                               policy="BA", metric="response_utility", contrast=contrast)
                row.extend(values(rec, "estimate low95 high95"))
            add("S4c", row)
    for rule in ("BA", "No-position"):
        for panel in PANELS:
            by_width = [data.one("decision_study/sharing/results/summary.csv", panel=panel, source="ALL", rule=rule, width=w)
                        for w in (1, 5, 50)]
            add("S4d", [int(panel[1]), float(by_width[1]["relative_ms"])] +
                [100 * float(r["overlap_reliability"]) for r in by_width] +
                [100 * float(r["overlap_same_rule50"]) for r in by_width[:2]])

    allocations = data.rows("decision_study/profile/results/allocations.csv")
    for arm in ("Uniform", "aI", "aM", "wI", "wM", "BA"):
        row = []
        for metric in ("p25", "response"):
            for panel in PANELS:
                screens = defaultdict(list)
                for r in allocations:
                    if r["allocation"] == arm and r["panel"] == panel:
                        screens[r["source"]].append(float(r[metric]))
                require(set(screens) == set(SCREENS), "Table S4e source weights")
                row.append(fmean(fmean(rs) for rs in screens.values()))
        add("S4e", row)

    for contrast in ("wI-aI", "wM-aM", "aM-aI", "wM-wI", "(wM-wI)-(aM-aI)", "BA-wM"):
        row = []
        for metric in ("p25", "response"):
            for panel in PANELS:
                if contrast == "BA-wM" and metric == "p25":
                    rec = data.one("decision_study/allocation/results/contrasts.csv", panel=panel, width=50, arm="Reliability")
                    row.extend(values(rec, "delta_pp low_pp high_pp"))
                else:
                    file = "interaction.csv" if contrast.startswith("(") else "paired.csv"
                    rec = data.one("decision_study/profile/results/" + file, panel=panel, metric=metric, contrast=contrast)
                    row.extend(values(rec, "point lo hi" if metric == "p25" else "point"))
        add("S4f", row)
    for contrast in ("CF-BA", "CF-wM"):
        for panel in PANELS:
            row = [int(panel[1])]
            for metric in ("p25", "response"):
                rec = data.one("decision_study/extensions/results/paired_and_leave_one_screen_out.csv",
                               contrast=contrast, panel=panel, metric=metric, omitted="none")
                row.extend(values(rec, "mean low high"))
            add("S4g", row)
    return tables


def source_labels(data):
    labels = defaultdict(list)
    def add(fig, value, fmt):
        labels[str(fig)].append(format(float(value), fmt))
    # Figure 1A contrasts come from two original retained source tables.
    d3_geometry = data.one("figures/figS1_refit.csv", panel="Responsive", contrast="PertRank − Euclidean")
    d3_compression = data.one("si/design_attenuation.csv", setting="E4 D3 responsive 20")
    add(1, 100 * float(d3_geometry["original"]), "+.2f")
    add(1, -100 * float(d3_compression["fixed_weight_coordinate_cost"]), "+.2f")
    for row in data.rows("figures_shared/Figure_1B_loadings.csv"):
        for field in row:
            if field.endswith("_fold"):
                add(1, row[field], ".1f")
    for row in data.rows("figures_shared/Figure_1CD_precision.csv"):
        add(1, row["delta_pp"], "+.3f")
    for row in data.rows("estimator_figure/values.csv"):
        if not row["comparison_or_input"].startswith("Input "):
            if row["panel"] == "B":
                add(2, row["estimate"], ".3f")
            else:
                add(2, 100 * float(row["estimate"]), "+.3f")
    for row in data.rows("figures_shared/Figure_3ABC_candidates.csv"):
        add(3, row["rank"], ".0f")
        if row["arm"] in ("E", "PC12"):
            add(3, row["weight"], ".4f")
        if row["arm"] == "E":
            add(3, row["raw_effect"], ".3f")
            add(3, row["reference_effect"], "+.3f")
            add(3, row["reference_rank"], ".0f")
    row = data.one("figures_shared/Figure_3D_counts.csv", source="pooled_counts")
    for field in ("lists", "gain", "loss", "turnover_same_precision", "no_turnover"):
        add(3, row[field], ".0f")
    for row in data.rows("programs/external_method_scores.csv"):
        add(4, row["utility"], ".5f")
    for row in data.rows("decision_study/profile/results/paired.csv"):
        if row["metric"] == "p25" and row["contrast"] in ("wM-Uniform", "BA-Uniform", "wM-aM", "BA-wM"):
            add(5, row["point"], "+.3f")
    for row in data.rows("depth/reference/sensitivity.csv"):
        if row["metric"] == "pp" and row["contrast"] in ("weighted", "shuffled", "fixed_pilot_weight"):
            add(5, row["avg"], "+.3f")
    return dict(labels)


def table1_key(row):
    return ":".join(row[k] for k in ("table_part", "query_panel", "mean_budget", "pilot_cells", "policy_or_arm"))


def read_si(tex):
    """Extract numeric cells from the v48 SI LaTeX tables, retaining row order and printed precision."""
    tex = re.sub(r"\\textbf\{Table (S\d+[a-z]?) \(continued\)\.\}", r"\\tabletitle{\1}", tex)
    parts = re.split(r"\\tabletitle\{(S\d+[a-z]?)\}", tex)
    tables = defaultdict(list)
    for table, body in zip(parts[1::2], parts[2::2]):
        if table == "S6":
            continue
        for _, block in re.findall(r"\\begin\{(tabular\*?|tabularx|longtable)\}(.*?)\\end\{\1\}", body, re.S):
            for line in block.splitlines():
                if "&" not in line or r"\\" not in line:
                    continue
                nums = []
                for cell in line.split(r"\\")[0].split("&"):
                    cell = cell.replace("−", "-").replace("$", "").replace(r"\%", "")
                    cell = re.sub(r"\\(?:midrule|toprule|bottomrule|textbf|textit|mathrm|mathbf|bfseries|emph)\b", "", cell)
                    cell = re.sub(r"\\(?:rightarrow|to)(?![A-Za-z])", " ", cell)
                    for literal in (r"\(", r"\)", "{", "}"):
                        cell = cell.replace(literal, "")
                    if re.fullmatch(r"[+\-\d.,\[\]/ %→\s]+", cell):
                        nums.extend(re.findall(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])", cell))
                if any("." in n for n in nums):
                    tables[table].append([str(Decimal(n)) for n in nums])
    return dict(tables)


def read_main(tex):
    section = tex.split(r"\begin{table}", 1)[1].split(r"\end{table}", 1)[0]
    table = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.split(r"\\")[0].split("&")]
        if len(cells) == 5 and cells[0] in ("1", "2"):
            for arm, val in zip(("BA", "CF"), cells[3:]):
                table[":".join(("A", *cells[:3], arm))] = val
        if len(cells) == 4 and all(x in ("Euclidean", "Geometry") for x in cells[:2]):
            arm = cells[0][0] + cells[1][0]
            for index, val in enumerate(cells[2:], 1):
                table[f"B:{index}:30:10:{arm}"] = val
    return table


def figure_pdf(pdf, labels, description):
    import fitz
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        require(len(doc) == 1, description)
        text = doc[0].get_text(sort=True).replace("−", "-").replace(",", "")
    for label in labels:
        require(re.search(r"(?<![.\d])" + re.escape(label) + r"(?![.\d])", text), f"{description} missing {label}")


def near_printed(x, printed, where):
    expected = Decimal(printed)
    quantum = Decimal(1).scaleb(expected.as_tuple().exponent)
    margin = 0.500001 * float(quantum) if quantum < 1 else 1e-9
    require(abs(float(x) - float(expected)) <= margin, f"{where}: published {printed}, source {x}")


def check(root, figures, paper):
    expected = json.loads((HERE / "v48_display.json").read_text())
    data = SourceTables(root / "Data_S1" / "source_data")
    evidence = data.rows("EVIDENCE_MAP.csv")
    locators = {name.strip() for row in evidence for name in row["relative_source"].split(";")}
    for name in sorted(locators):
        require((data.root / name).exists(), f"Evidence index references a missing source: {name}")
    main = {table1_key(r): r["display_three_decimals"] for r in data.rows("v42_table1/values.csv")}
    require(main == expected["table1"], "Published Table 1 values or arm identities differ")
    si = expected["si"]
    labels = source_labels(data)
    require(labels == expected["figure_labels"], "Source values differ from the published figure labels")

    counts = {}
    with (HERE / "table_corrections.csv").open(newline="") as file:
        corrections = {(r["table"], int(r["row"]), int(r["numeric_position"])): r for r in csv.DictReader(file)}
    applied = []
    for key, rows in source_rows(data).items():
        require(len(rows) == len(si[key]), f"Table {key} row count")
        for index, (source, printed) in enumerate(zip(rows, si[key]), 1):
            require(len(source) == len(printed), f"Table {key}, row {index}: column count")
            for position, (value, display) in enumerate(zip(source, printed), 1):
                correction = corrections.get((key, index, position))
                if correction:
                    require(display == correction["direct_rounding"], "Resolved correction differs from the current printed value")
                    require(Decimal(str(value)) == Decimal(correction["unrounded"]), "Unexpected change in the retained estimate")
                    applied.append(correction)
                near_printed(value, display, f"Table {key}, row {index}, value {position}")
        counts[key] = sum(map(len, rows))

    require(set(counts) == set(si), "All published numerical tables must have a source comparison")
    require(len(applied) == len(corrections), "Unapplied correction")
    category = data.one("mechanism/results/category_matching.csv", readout="ASH")
    require((int(float(category["in"])), int(float(category["out"])), int(category["lists"])) == (69, 47, 72), "Note S5")
    require(abs(float(category["pp"]) - 100*22/720) < 1e-10, "Note S5 category percentage")
    deletion = data.rows("decision_study/checks/results/drop_one_candidate.csv")
    delta = [100 * float(r["equal_source_delta_P10"]) for r in deletion if r["omitted"] != "BASELINE"]
    require(len(delta) == len({r["omitted"] for r in deletion if r["omitted"] != "BASELINE"}) == 75, "75 distinct candidate omissions")
    near_printed(min(delta), "0.369", "Candidate omission minimum")
    near_printed(max(delta), "0.684", "Candidate omission maximum")
    omit = data.one("decision_study/checks/results/omit_GBP1.csv", analysis="omit_GBP1_both_directions")
    near_printed(100*float(omit["delta_P10"]), "0.577", "Removal of GBP1")
    report = {"table_1_cells":len(main), "full_precision_SI_source_values":counts,
              "evidence_map_entries":len(evidence), "source_file_or_directory_locations":len(locators),
              "total_SI_values_from_source_rows":sum(counts.values()), "main_figure_labels_from_source":sum(map(len, labels.values())),
              "candidate_omissions":len(delta), "recovery_pilot_inputs":384,
              "direct_matches_with_printed_SI":sum(counts.values()),
              "published_rounding_differences":[],
              "resolved_rounding_corrections":applied}
    if paper:
        with ZipFile(paper) as archive:
            prefixes = [s[:-len("LaTeX/main.tex")] for s in archive.namelist() if s.endswith("LaTeX/main.tex")]
            require(len(prefixes) == 1, "Use the v48 manuscript source ZIP")
            prefix = prefixes[0] + "LaTeX/"
            require(read_si(archive.read(prefix + "SI.tex").decode()) == si, "Supplemental table display differs")
            require(read_main(archive.read(prefix + "main.tex").decode()) == main, "Manuscript Table 1 differs")
            for index, entries in labels.items():
                figure_pdf(archive.read(prefix + f"figures/Figure_{index}.pdf"), entries, f"Paper Figure {index}")
            # v48 checks every final graphic, including the supplemental figures
            # and graphical abstract, against the same published pixel contract.
            import hashlib
            import io
            import fitz
            from PIL import Image
            pixel_contract = json.loads((root / "Figure_source/published_pixels.json").read_text())
            for name, expected_pixels in pixel_contract.items():
                payload = archive.read(prefixes[0] + name)
                if name.endswith(".pdf"):
                    with fitz.open(stream=payload, filetype="pdf") as document:
                        require(len(document) == 1, "Paper graphic page count: " + name)
                        pix = document[0].get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csRGB, alpha=False)
                        observed_pixels = [pix.width, pix.height, hashlib.sha256(pix.samples).hexdigest()]
                else:
                    with Image.open(io.BytesIO(payload)) as image:
                        observed_pixels = [*image.size, hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()]
                require(observed_pixels == expected_pixels, "Paper v48 graphic pixels differ: " + name)
        report["paper_publication_graphics_pixel_matches"] = len(pixel_contract)
        report["printed_SI_values_checked_against_v48"] = sum(len(row) for rows in si.values() for row in rows)
        report["paper_SI_tables"] = len(si)
        report["paper_vector_labels_checked"] = sum(map(len, labels.values()))
    if figures:
        for index, entries in labels.items():
            figure_pdf((figures / f"Figure_{index}.pdf").read_bytes(), entries, f"Regenerated Figure {index}")
        report["regenerated_vector_labels_checked"] = sum(map(len, labels.values()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Reconstructed PRW directory containing Data_S1/source_data")
    parser.add_argument("--paper", type=Path, help="v48 paper ZIP containing LaTeX/main.tex, SI.tex and vector figures")
    parser.add_argument("--figures", type=Path, help="Directory containing regenerated Figure_1.pdf through Figure_5.pdf")
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.figures, args.paper), indent=2))


if __name__ == "__main__":
    main()
