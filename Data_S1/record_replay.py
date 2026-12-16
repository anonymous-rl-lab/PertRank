"""Recompute shortlist comparisons from retained profile inputs and paired pilot outcomes."""
from pathlib import Path
import json
import runpy
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "source_data"
STUDY = DATA / "decision_study"


def compare_tables(out, reference, files):
    for name in files:
        actual = pd.read_csv(out / name)
        expected = pd.read_csv(reference / name)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-10)
    return sorted(files)


def launch(script, *arguments):
    subprocess.run([sys.executable, "-B", str(script), *map(str, arguments)], check=True, cwd=DATA)


def run(output):
    """Reaggregate retained inputs; keep a per-step record of the starting material."""
    results = {}
    launch(DATA / "v42_table1/build.py", "--check", DATA / "v42_table1/values.csv")
    results["main_table_1"] = "16 values checked against paired and screen-level observations."
    allocation_ref = STUDY / "allocation/results"
    allocation_out = output / "allocation"
    allocation_out.mkdir()
    summarize = runpy.run_path(str(STUDY / "allocation/summarize.py"))["summarize"]
    summarize(pd.read_csv(allocation_ref / "inputs.csv"), allocation_out)
    results["allocation_from_pilot_outcomes"] = compare_tables(
        allocation_out, allocation_ref, [p.name for p in allocation_out.glob("*.csv")]
    )
    profile_ref = STUDY / "profile/results"
    profile_out = output / "profile"
    profile_out.mkdir()
    profile = runpy.run_path(str(STUDY / "profile/build.py"))
    paired = pd.read_csv(profile_ref / "allocations.csv")
    profile["summarize"](paired).to_csv(profile_out / "paired.csv", index=False)
    profile["summarize"](paired, interaction=True).to_csv(profile_out / "interaction.csv", index=False)
    profile["program_contrasts"](DATA).to_csv(profile_out / "program.csv", index=False)
    profile["d4_increments"](DATA).to_csv(profile_out / "D4.csv", index=False)
    results["profile_from_retained_allocations"] = compare_tables(
        profile_out, profile_ref, [p.name for p in profile_out.glob("*.csv")]
    )
    for name, program, args in [
        ("checks", "checks/check_evidence.py", []),
        ("synthesis", "synthesis/build.py", []),
        ("extensions", "extensions/build.py", ["--profile", profile_ref]),
        ("margins", "margins/check.py", []),
    ]:
        out = output / name
        launch(STUDY / program, DATA, out, *args)
        results[name] = compare_tables(out, STUDY / name / "results",
                                       [p.name for p in (STUDY / name / "results").glob("*.csv")])
    launch(DATA / "mechanism/run.py", output / "mechanism")
    results["mechanism"] = json.loads((output / "mechanism/receipt.json").read_text())
    depth = DATA / "depth"
    depth_out = output / "depth"
    shutil.copytree(depth / "paired_inputs", depth_out)
    # The groups means are fully specified by the per-pilot changes. Use the
    # published aggregation order to give screens equal weight on both panels.
    groups = pd.read_csv(depth_out / "channels_full/groups.csv")
    keys = ["panel", "score", "group"]
    averages = groups.drop(columns=["source", "repeat"]).groupby(keys).mean()
    averages["hit_in"] = averages["in_hits"] / averages["in"]
    averages["hit_out"] = averages["out_hits"] / averages["out"]
    fields = list(pd.read_csv(depth / "reference/groups_mean.csv", nrows=0).columns)
    averages.reset_index()[fields].to_csv(depth_out / "channels_full/groups_mean.csv", index=False)
    for script in ["summary.py", "intervals.py"]:
        launch(depth / script, depth_out)
    results["depth_from_paired_inputs"] = compare_tables(
        depth_out, depth / "reference", ["summary.csv", "sensitivity.csv", "groups_mean.csv", "eight_settings.csv"]
    )
    summarize_selection = runpy.run_path(str(HERE / "selection_evidence.py"))["summarize"]
    results["selection_evidence"] = summarize_selection(output)
    (output / "selection_evidence.json").write_text(json.dumps(results["selection_evidence"], indent=2) + "\n")
    results["level"] = "Paired-record replay with profile and candidate-level mechanism inputs."
    return results
