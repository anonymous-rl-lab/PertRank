#!/usr/bin/env python3
"""Publication redraw of PRW v45 Figures S1–S5 from unchanged archived values.

Run from any directory:
    python render_supp_1_5.py --out-dir ../revised_figures

This renderer fits no model and performs no experimental resampling. Source
hashes are verified before rendering. Original precision units are retained.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

BASE = Path(__file__).resolve().parent
DATA = BASE / "supp_1_5_data"
INK, SUB, RULE, BAND = "#173247", "#526A7C", "#D4E0E7", "#F1F5F8"
TEAL, NAVY, GREY, ORANGE, PURPLE = "#007F7B", "#28527A", "#788B9C", "#C26032", "#8060A8"
PLUM = "#9A678E"
RECORDS, CHECKS = [], []


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6,
        "axes.labelsize": 8.6, "axes.titlesize": 10.2,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.4,
        "legend.fontsize": 8.1, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": SUB,
        "xtick.color": SUB, "ytick.color": SUB,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "xtick.major.width": .65,
        "ytick.major.width": .65, "grid.color": RULE,
        "grid.linewidth": .55, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "prw-v46-supp-1-5", "axes.unicode_minus": True,
        "savefig.facecolor": "white", "mathtext.fontset": "dejavusans",
    })


def verify_inputs():
    for row in json.loads((DATA / "PROVENANCE.json").read_text()):
        digest = hashlib.sha256((DATA / row["file"]).read_bytes()).hexdigest()
        assert digest == row["sha256"], f"Changed source: {row['file']}"
    CHECKS.append("All 10 archived source files match their recorded SHA-256 values.")


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def value(row, key):
    return float(row[key]) if row[key] != "" else None


def record(figure, panel, name, estimate, low=None, high=None, source=""):
    if low is not None:
        assert high is not None and low <= estimate <= high, (figure, panel, name)
    RECORDS.append({"figure": figure, "panel": panel, "item": name,
                    "estimate": estimate, "lower": low, "upper": high,
                    "source": source})


def title(ax, letter, text):
    ax.set_title(text, loc="left", fontweight="bold", color=INK, pad=11)
    ax.text(-.085, 1.065, letter, fontsize=12, fontweight="bold",
            transform=ax.transAxes, ha="right", va="bottom", color=INK)


def point(ax, x, y, lo=None, hi=None, color=TEAL, marker="o", size=5, label=None):
    if lo is None or hi is None:
        ax.plot(x, y, marker, color=color, markersize=size, markeredgecolor="white",
                markeredgewidth=.55, label=label, zorder=4)
    else:
        ax.errorbar(x, y, xerr=np.array([[x-lo], [hi-x]]), fmt=marker,
                    color=color, ecolor=color,
                    capsize=2.2, markersize=size, linewidth=1.0,
                    markeredgecolor="white", markeredgewidth=.45,
                    label=label, zorder=4)


def zero(ax):
    ax.axvline(0, color=SUB, linewidth=.8, zorder=1)
    ax.grid(axis="x", linewidth=.55, color=RULE, zorder=0)
    ax.set_axisbelow(True)


def legend_handle(color, marker, label, line=True):
    return Line2D([0], [0], color=color, marker=marker, markersize=5,
                  markeredgecolor="white", markeredgewidth=.45,
                  linewidth=1 if line else 0, label=label)


def save(fig, out, n):
    fig.canvas.draw()
    name = f"Supplementary_Figure_{n}"
    fig.savefig(out / (name + ".pdf"), metadata={
        "Title": f"PRW Figure S{n}", "Creator": "PRW v46 figure refinement",
        "CreationDate": None, "ModDate": None,
    })
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})
    fig.savefig(out / (name + ".png"), dpi=200)
    plt.close(fig)


def fig_s1(out):
    rows = read("figS1_refit.csv")
    assert len(rows) == 4
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.25), sharex=True)
    for ax, panelname, letter in zip(axes, ["Responsive", "Terciles"], "AB"):
        rr = [r for r in rows if r["panel"] == panelname]
        for j, r in enumerate(rr):
            ax.axhspan(j-.40, j+.40, color=BAND if j == 0 else "white", zorder=0)
            point(ax, value(r, "original"), j+.22, color=TEAL, marker="D", size=5.7)
            point(ax, value(r, "refit_mean"), j, value(r, "empirical_low"),
                  value(r, "empirical_high"), color=ORANGE, marker="o")
            fixed = value(r, "fixed_weight_mean")
            if fixed is not None:
                point(ax, fixed, j-.22, color=PURPLE, marker="s")
            record("S1", letter, panelname + ": " + r["contrast"] + ", original",
                   value(r, "original"), source="figS1_refit.csv")
            record("S1", letter, panelname + ": " + r["contrast"] + ", refit",
                   value(r, "refit_mean"), value(r, "empirical_low"),
                   value(r, "empirical_high"), "figS1_refit.csv")
            if fixed is not None:
                record("S1", letter, panelname + ": " + r["contrast"] + ", fixed weights",
                       fixed, source="figS1_refit.csv")
        zero(ax)
        ax.set_yticks([0, 1], ["vs. Euclidean", "vs. unweighted"])
        ax.set_ylim(1.48, -.52)
        ax.set_xlim(-.013, .041)
        ax.set_xticks([-.01, 0, .01, .02, .03, .04])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("Change in P@25 with PRW (G)", labelpad=6)
        title(ax, letter, "Responsive queries" if letter == "A" else "Expression terciles")
    handles = [legend_handle(TEAL, "D", "Original fixed cells", False),
               legend_handle(ORANGE, "o", "Refitted weights: mean and empirical range"),
               legend_handle(PURPLE, "s", "Fixed weights: mean with resampled effects", False)]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False,
               bbox_to_anchor=(.53, .064), handlelength=1.5, labelspacing=.36)
    fig.text(.5, .026, "Fixed-weight means are available for comparisons with Euclidean weighting.",
             fontsize=7.7, color=SUB, ha="center")
    fig.subplots_adjust(left=.16, right=.98, top=.85, bottom=.39, wspace=.63)
    CHECKS.append("S1: 4 original estimates, 4 refit means/ranges and 2 archived fixed-weight means retained; missing means were not imputed.")
    save(fig, out, 1)


class Canvas:
    def __init__(self, height):
        self.fig = plt.figure(figsize=(7, height/72), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, 504), ylim=(height, 0))
        self.ax.axis("off")
        self.height = height

    def text(self, x, y, s, size=8.7, color=INK, bold=False, ha="left"):
        return self.ax.text(x, y, s, fontsize=size, color=color,
                            fontweight="bold" if bold else "normal", ha=ha,
                            va="center", linespacing=1.17, zorder=10)

    def line(self, x, y, X, Y, color=RULE, lw=.65):
        self.ax.plot([x, X], [y, Y], color=color, lw=lw, zorder=1)

    def band(self, x, y, w, h, color=BAND, z=0):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=z))

    def head(self, y, letter, label, size=10.0):
        self.band(4, y-10.5, 496, 21)
        self.text(8, y, letter, 12, INK, True)
        self.text(25, y, label, size, INK, True)

    def axis(self, x, X, top, bottom, limits, ticks, decimals=2):
        a, b = limits
        scale = lambda v: x+(v-a)/(b-a)*(X-x)
        for v in ticks:
            self.line(scale(v), top, scale(v), bottom, SUB if v == 0 else RULE, .8 if v == 0 else .55)
            self.text(scale(v), bottom+9, "0" if v == 0 else f"{v:.{decimals}f}",
                      8.0, SUB, ha="center")
        self.line(x, bottom, X, bottom)
        return scale

    def whisker(self, x, y, estimate, lo, hi, color=TEAL, marker="o"):
        assert lo <= estimate <= hi
        self.line(x(lo), y, x(hi), y, color, 1)
        for val in [lo, hi]:
            self.line(x(val), y-2.2, x(val), y+2.2, color, .85)
        self.ax.plot(x(estimate), y, marker=marker, ms=5.1, color=color,
                     markeredgecolor="white", markeredgewidth=.5, zorder=5)


def signed(x, digits=4):
    return f"{x:+.{digits}f}".replace("-", "−")


def interval_text(lo, hi, digits=4):
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]".replace("-", "−")


def fig_s2(out):
    mix = json.loads((DATA / "mixscale_results.json").read_text())
    rv = json.loads((DATA / "rvalues_summary.json").read_text())
    assert not rv["pending_tasks"]
    c = Canvas(490)
    c.head(15, "A", "D3  |  P@25 by native output and comparison method")
    variants = ["Mixscale_beta_weight", "Mixscale_native_signed_z", "Mixscale_native_log2FC"]
    short = ["Coefficient", "Signed z", "Log₂ fold change"]
    x = c.axis(159, 421, 30, 122, (0, .35), [0, .05, .1, .15, .2, .25, .3, .35])
    for i, key in enumerate(["Unweighted", "Euclidean", "PertRank"] + variants):
        val = mix["means"][key]
        lab = ["Unweighted", "Euclidean", "PRW (G)"][i] if i < 3 else "Mixscale: " + short[i-3].lower()
        col = [GREY, NAVY, TEAL][i] if i < 3 else PURPLE
        y = 38 + 15*i
        c.text(8, y, lab, 8.6, bold=i == 2)
        c.band(x(0), y-4.2, x(val)-x(0), 8.4, col, z=3)
        c.text(494, y, f"{val:.4f}", 9, col, True, "right")
        record("S2", "A", key, val, source="mixscale_results.json")
    c.head(153, "B", "PRW (G) − Mixscale")
    c.text(398, 153, "ΔP@25", 8.4, NAVY, True, "right")
    c.text(494, 153, "95% interval", 8.4, NAVY, True, "right")
    x = c.axis(146, 339, 169, 224, (-.005, .303), [0, .1, .2, .3], 1)
    for i, (key, label) in enumerate(zip(variants, short)):
        v = mix["comparisons"]["PertRank - " + key]
        estimate, lo, hi = v["diff"], *v["conditional_ci95"]
        np.testing.assert_allclose(mix["means"]["PertRank"]-mix["means"][key], estimate, atol=1e-13)
        y = 178 + 18*i
        c.text(8, y, label)
        c.whisker(x, y, estimate, lo, hi, PURPLE)
        c.text(399, y, signed(estimate), 8.8, PURPLE, True, "right")
        c.text(494, y, interval_text(lo, hi), 8.2, SUB, ha="right")
        record("S2", "B", label, estimate, lo, hi, "mixscale_results.json")
    c.head(256, "C", "P@K on common queries with both rvalues priors")
    tasks = ["D4_Rest", "D4_Stim8hr", "External_D3_Rest", "External_D1_Rest", "External_D2_Rest"]
    labels = ["D4 rest", "D4 stimulated", "D3 external RNA", "D1 external RNA", "D2 external RNA"]
    methods = ["raw", "Euclidean", "PertRank", "rvalues_conjugate", "rvalues_nonparametric"]
    # Fixed right-aligned columns keep numerical precision and coverage legible.
    cols = [103, 162, 230, 290, 348, 412, 494]
    names = ["K", "Queries", "Unweighted", "Euclidean", "PRW (G)", "Conjugate", "Nonparametric"]
    c.text(8, 279, "Task", 8.2, NAVY, True)
    for xx, label in zip(cols, names):
        c.text(xx, 279, label, 8.0, NAVY, True, "right")
    c.line(8, 288, 496, 288)
    contrasts = []
    for i, (task, label) in enumerate(zip(tasks, labels)):
        v = rv["tasks"][task]
        cov = v["coverage"]
        k = 25 if i < 2 else 10
        vals = [k, f"{cov['evaluated_queries']}/{cov['original_queries']}"] + [f"{v['means'][m]:.4f}" for m in methods]
        y = 299 + i*15.2
        if i % 2:
            c.band(4, y-7.6, 496, 15.2)
        c.text(8, y, label, 8.2)
        for index, (xx, cell) in enumerate(zip(cols, vals)):
            c.text(xx, y, str(cell), 8.5, TEAL if index == 4 else INK, index == 4, "right")
        for key in methods:
            record("S2", "C", task + ": " + key, v["means"][key], source="rvalues_summary.json")
        comp = v["comparisons"]["PertRank - rvalues_nonparametric"]
        estimate = comp["difference_P_at_K"]
        np.testing.assert_allclose(v["means"]["PertRank"]-v["means"]["rvalues_nonparametric"], estimate, atol=1e-13)
        contrasts.append((label, estimate, *comp["conditional_ci95"]))
    c.head(386, "D", "PRW (G) − nonparametric rvalues")
    c.text(398, 386, "ΔP@K", 8.4, NAVY, True, "right")
    c.text(494, 386, "95% interval", 8.4, NAVY, True, "right")
    x = c.axis(132, 339, 402, 472, (-.002, .10), [0, .02, .04, .06, .08, .10])
    for i, (label, estimate, lo, hi) in enumerate(contrasts):
        y = 409 + i*14.2
        c.text(8, y, label, 8.2)
        c.whisker(x, y, estimate, lo, hi)
        c.text(399, y, signed(estimate), 8.8, TEAL, True, "right")
        c.text(494, y, interval_text(lo, hi), 8.2, SUB, ha="right")
        record("S2", "D", label, estimate, lo, hi, "rvalues_summary.json")
    CHECKS.append("S2: all 6 native scores, 3 Mixscale contrasts, 5 task rows × 5 means, query coverage and 5 prior contrasts retained. All 8 contrasts equal their corresponding mean differences.")
    save(c.fig, out, 2)


def fig_s3(out):
    fig = plt.figure(figsize=(7, 6.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.32], wspace=.61, hspace=.68)
    top = gs[0, 0].subgridspec(2, 1, hspace=.88)
    a, a2 = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    b, c, d = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    rows = read("figS3a_energy.csv")
    upper = [r for r in rows if r["measure"] == "P@25 gain over Euclidean"]
    for i, r in enumerate(upper):
        point(a, float(r["value"]), i, color=TEAL if i == 0 else GREY, marker="D" if i == 0 else "o")
        record("S3", "A", r["measure"] + ": " + r["arm"], float(r["value"]), source="figS3a_energy.csv")
    a.set_yticks([0, 1], ["PRW (G)", "Deep energy"])
    a.set_ylim(1.6, -.6)
    a.set_xlim(0, .06)
    a.set_xticks([0, .02, .04, .06])
    a.set_xlabel("P@25 gain over Euclidean", labelpad=4)
    a.grid(axis="x", color=RULE)
    title(a, "A", "Energy and reliability")
    for j, metric in enumerate(["Pearson correlation", "Spearman correlation"]):
        for arm, off, col, marker in [("Euclidean", -.13, NAVY, "s"), ("PertRank", .13, TEAL, "D")]:
            r = next(r for r in rows if r["measure"] == metric and r["arm"] == arm)
            point(a2, float(r["value"]), j+off, color=col, marker=marker)
            record("S3", "A", metric + ": " + arm, float(r["value"]), source="figS3a_energy.csv")
    a2.set_yticks([0, 1], ["Pearson", "Spearman"])
    a2.set_xlim(.4, .85)
    a2.set_xticks([.4, .5, .6, .7, .8])
    a2.set_ylim(1.5, -.5)
    a2.set_xlabel("Agreement with deep-energy weight", labelpad=4)
    a2.grid(axis="x", color=RULE)
    rows = read("figS3b_directions.csv")
    for i, r in enumerate(rows):
        point(b, value(r, "value"), i, value(r, "low"), value(r, "high"), marker="D")
        record("S3", "B", r["directions"], value(r, "value"), value(r, "low"), value(r, "high"), "figS3b_directions.csv")
    b.set_yticks(range(5), [r["directions"] for r in rows])
    b.set_ylim(4.5, -.6)
    b.set_xlim(-.02, .055)
    b.set_xticks([-.02, 0, .02, .04])
    zero(b)
    b.set_xlabel("P@25 gain over Euclidean")
    b.set_ylabel("Discounted control directions", labelpad=6)
    title(b, "B", "Direction specificity")
    rows = read("figS3c_nonquery.csv")
    settings = ["Replogle, 20", "Replogle, 50", "D3, 20"]
    for j, setting in enumerate(settings):
        for key, col, off, marker in [("gene_set_change", NAVY, -.21, "s"),
                                     ("metric_change", TEAL, 0, "D"),
                                     ("reported_sensitivity", PURPLE, .21, "o")]:
            r = next(r for r in rows if r["setting"] == setting and r["contrast"] == key)
            point(c, value(r, "value"), j+off, value(r, "low"), value(r, "high"), color=col, marker=marker)
            record("S3", "C", setting + ": " + key, value(r, "value"), value(r, "low"), value(r, "high"), "figS3c_nonquery.csv")
    c.set_yticks(range(3), settings)
    c.set_ylim(2.6, -.6)
    c.set_xlim(-.035, .066)
    c.set_xticks([-.02, 0, .02, .04, .06])
    zero(c)
    c.set_xlabel("Difference in P@25")
    title(c, "C", "Non-query information")
    c.legend(handles=[legend_handle(col, marker, lab) for col, marker, lab in
                      [(NAVY, "s", "Gene-set change"), (TEAL, "D", "Matched metric change"),
                       (PURPLE, "o", "Combined change")]],
             loc="upper left", bbox_to_anchor=(-.03, -.27), frameon=False,
             borderaxespad=0, handlelength=1.5, labelspacing=.5)
    rows = read("figS3d_adjustments.csv")
    settings = [(donor, guide) for donor in ["D3", "D1", "D2"] for guide in ["A", "B"]]
    for j, (donor, guide) in enumerate(settings):
        for arm, col, off, marker in [("Up only", PURPLE, -.21, "^"),
                                     ("Down only", ORANGE, 0, "v"),
                                     ("PertRank", TEAL, .21, "D")]:
            r = next(r for r in rows if r["donor"] == donor and r["guide"] == guide and r["arm"] == arm)
            point(d, value(r, "value"), j+off, value(r, "low"), value(r, "high"), color=col, marker=marker)
            record("S3", "D", donor + ": guide " + guide + ": " + arm,
                   value(r, "value"), value(r, "low"), value(r, "high"), "figS3d_adjustments.csv")
    d.set_yticks(range(6), [f"{donor} · guide {guide}" for donor, guide in settings])
    d.set_ylim(5.6, -.6)
    d.set_xlim(0, .038)
    d.set_xticks([0, .01, .02, .03])
    zero(d)
    d.set_xlabel("P@25 gain over Euclidean")
    title(d, "D", "Weight adjustments")
    d.legend(handles=[legend_handle(col, marker, lab) for col, marker, lab in
                      [(PURPLE, "^", "Up only"), (ORANGE, "v", "Down only"), (TEAL, "D", "PRW (G)")]],
             loc="upper left", bbox_to_anchor=(-.03, -.27), frameon=False,
             borderaxespad=0, handlelength=1.5, labelspacing=.5)
    fig.legend(handles=[legend_handle(NAVY, "s", "Euclidean", False),
                        legend_handle(TEAL, "D", "PRW (G)", False)],
               loc="center", bbox_to_anchor=(.323, .583), ncol=2,
               frameon=False, fontsize=8.0, columnspacing=1.4, handletextpad=.4)
    fig.subplots_adjust(left=.165, right=.98, top=.925, bottom=.19)
    CHECKS.append("S3: all 6 energy/correlation values, 5 direction contrasts, 9 query-exclusion contrasts and 18 within-guide adjustment contrasts retained with unchanged intervals.")
    save(fig, out, 3)


def fig_s4(out):
    curves, eq = read("figS4_curves.csv"), read("figS4_equivalence.csv")
    assert len(curves) == 21 and len(eq) == 6
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.45))
    axes = axes.ravel()
    for ax, donor, letter in zip(axes, ["D3", "D2", "D4"], "ABC"):
        rows = [r for r in curves if r["donor"] == donor]
        x = [value(r, "depth") for r in rows]
        for k in range(1, 6):
            y = [value(r, f"anchor{k}") for r in rows]
            ax.plot(x, y, color="#C5D0D7", lw=.7, zorder=1)
            for xx, yy in zip(x, y):
                record("S4", letter, f"{donor} {xx:g} cells anchor{k}", yy, source="figS4_curves.csv")
        y = [value(r, "raw_mean") for r in rows]
        ax.plot(x, y, color=GREY, lw=1.8, marker="o", ms=3.4, zorder=3)
        for r in rows:
            np.testing.assert_allclose(np.mean([value(r, f"anchor{k}") for k in range(1, 6)]), value(r, "raw_mean"), atol=1e-14)
            record("S4", letter, f"{donor} {r['depth']} cells mean", value(r, "raw_mean"), source="figS4_curves.csv")
        for method, col in [("Euclidean", NAVY), ("PertRank", TEAL)]:
            score = value(rows[0], method)
            assert all(value(r, method) == score for r in rows)
            ax.axhline(score, color=col, linestyle="--", linewidth=1)
            e = next(r for r in eq if r["donor"] == donor and r["method"] == method)
            if value(e, "value") is not None:
                ax.plot(value(e, "value"), score, "D", color=col, markersize=5.2,
                        markeredgecolor="white", markeredgewidth=.4, zorder=5)
                # Published inverse estimates must still land on the archived mean curve.
                np.testing.assert_allclose(np.interp(value(e, "value"), x, y), score, atol=1e-13)
            record("S4", letter, donor + ": 20-cell " + method, score, source="figS4_curves.csv")
        ax.set_xlabel("Input cells per target")
        ax.set_ylabel("P@25")
        ax.set_xlim(18.5, 51.5)
        ax.set_xticks([20, 30, 40, 50])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.grid(axis="y", linewidth=.5, alpha=.7)
        title(ax, letter, f"{donor} | measured depth")
    ax = axes[3]
    for j, donor in enumerate(["D3", "D2", "D4"]):
        for method, col, off in [("Euclidean", NAVY, -.14), ("PertRank", TEAL, .14)]:
            r = next(r for r in eq if r["donor"] == donor and r["method"] == method)
            estimate, lo, hi = value(r, "value"), value(r, "low"), value(r, "high")
            if estimate is None:
                # An unresolved left boundary is not an estimate at 20 cells.
                ax.annotate("", xy=(19.0, j+off), xytext=(hi, j+off),
                            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2})
                ax.plot([hi, hi], [j+off-.045, j+off+.045], color=col, linewidth=1)
                RECORDS.append({"figure": "S4", "panel": "D", "item": donor + ": " + method + ", left boundary",
                                "estimate": None, "lower": None, "upper": hi, "source": "figS4_equivalence.csv"})
            else:
                point(ax, estimate, j+off, lo, hi, color=col, marker="D")
                record("S4", "D", donor + ": " + method, estimate, lo, hi, "figS4_equivalence.csv")
    ax.set_yticks([0, 1, 2], ["D3", "D2", "D4"])
    ax.set_ylim(2.6, -.6)
    ax.set_xlim(18, 44)
    ax.set_xticks([20, 25, 30, 35, 40])
    ax.axvline(20, color=SUB, lw=.7)
    ax.grid(axis="x", linewidth=.5)
    ax.set_xlabel("Equivalent unweighted input cells")
    title(ax, "D", "Ranking-input equivalents")
    handles = [Line2D([0], [0], color=GREY, lw=1.8, label="Unweighted mean"),
               Line2D([0], [0], color=NAVY, ls="--", label="Euclidean, 20 cells"),
               Line2D([0], [0], color=TEAL, ls="--", label="PRW (G), 20 cells")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.51, .025), fontsize=7.9, handlelength=2.0,
               columnspacing=1.6)
    fig.subplots_adjust(left=.115, right=.98, top=.915, bottom=.16,
                        wspace=.46, hspace=.62)
    CHECKS.append("S4: 105 anchor values, 21 means, 6 weighted reference levels and 6 inverse records retained. All means equal their 5-anchor averages and all identified inverse estimates interpolate to the weighted score. D3 Euclidean remains an unresolved left boundary, not an estimated value of 20.")
    save(fig, out, 4)


def average_ranks(x):
    x = np.asarray(x)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    start = 0
    while start < len(x):
        stop = start+1
        while stop < len(x) and x[order[stop]] == x[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start+1+stop)/2
        start = stop
    return ranks


def fig_s5(out):
    rows = read("design_attenuation.csv")
    assert len(rows) == 14
    x = np.array([value(r, "query_row_energy_attenuation_percent") for r in rows])
    loss = np.array([value(r, "fixed_weight_coordinate_cost") for r in rows])
    score = np.array([value(r, "pertrank_score") for r in rows])
    rel = loss/score
    np.testing.assert_allclose(rel, [value(r, "relative_cost_fraction") for r in rows], atol=1e-15)
    rho = [float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1]) for y in [loss, rel]]
    np.testing.assert_allclose(rho, [.9472527472527472, .621978021978022], atol=1e-12)
    settings = [("T cells", ORANGE, "o", "T cells (D3, D1)"),
                ("KOLF", PURPLE, "s", "KOLF iPSCs"),
                ("Replogle", NAVY, "D", "Replogle K562"),
                ("Orion", TEAL, "^", "Orion HCT116")]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.7))
    for ax, y, ylabel, letter, heading, r in zip(
            axes, [loss, rel*100], ["Fixed-weight readout cost (P@K)", "Relative readout cost (%)"],
            "AB", ["Absolute cost", "Relative cost"], rho):
        for source, col, marker, label in settings:
            mask = np.array([row["source"] == source for row in rows])
            ax.scatter(x[mask], y[mask], c=col, s=34, marker=marker,
                       edgecolors="white", linewidths=.55, zorder=4)
        ax.set_xlabel("Query-row energy attenuation (%)", labelpad=6)
        ax.set_ylabel(ylabel, labelpad=5)
        title(ax, letter, heading)
        ax.text(.035, .945, rf"Spearman $\rho$ = {r:.3f}", transform=ax.transAxes,
                fontsize=8.5, va="top", color=INK)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_ylim(-.001 if letter == "A" else -.7, .045 if letter == "A" else 18)
        ax.grid(linewidth=.55)
        ax.set_axisbelow(True)
        for row, xx, yy in zip(rows, x, y):
            record("S5", letter, row["setting"] + ": x(attenuation %)", xx, source="design_attenuation.csv")
            record("S5", letter, row["setting"] + ": y(readout cost)", yy, source="design_attenuation.csv")
        record("S5", letter, "Descriptive Spearman rho", r, source="design_attenuation.csv")
    fig.legend(handles=[legend_handle(col, marker, label, False) for _, col, marker, label in settings],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.52, .065),
               columnspacing=2.2, handletextpad=.6, labelspacing=.7)
    fig.text(.5, .025, "14 correlated design settings; descriptive associations.",
             fontsize=7.7, color=SUB, ha="center")
    fig.subplots_adjust(left=.115, right=.98, bottom=.32, top=.85, wspace=.46)
    CHECKS.append("S5: all 14 settings preserved in both panels; relative costs and descriptive rho values independently reproduced from archived table precision. No trend, interval or significance test was added.")
    save(fig, out, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configure()
    verify_inputs()
    for renderer in [fig_s1, fig_s2, fig_s3, fig_s4, fig_s5]:
        renderer(out)
    with (out / "S1_S5_plotted_values.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["figure", "panel", "item", "estimate", "lower", "upper", "source"])
        writer.writeheader()
        writer.writerows(RECORDS)
    receipt = {"figures": [f"Supplementary_Figure_{n}" for n in range(1, 6)],
               "source_files_verified": 10, "plotted_records": len(RECORDS),
               "checks": CHECKS, "width_points": 504,
               "scientific_values_changed": False, "statistical_units": "Original P@K units retained; relative cost panel is percent as in v45."}
    (out / "S1_S5_render_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
