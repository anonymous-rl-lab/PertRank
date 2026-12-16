"""Offline matched-recipient depth replay. Uses Data_S2 alongside Data_S1."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
S2 = ROOT / "Data_S2"


def check(out):
    """Validate every endpoint and bound, not only the plotted estimates."""
    import pandas as pd
    checks = {}
    for p in sorted((HERE / "reference").glob("*.csv")):
        q = (out / "shuffle" if p.name == "conditional_checks.csv" else out) / p.name
        a, b = pd.read_csv(p), pd.read_csv(q)
        pd.testing.assert_frame_equal(a, b, rtol=1e-11, atol=1e-11)
        checks[p.name] = {"rows": len(a), "columns": len(a.columns),
                          "numeric_max_abs_diff": float((a.select_dtypes("number") - b.select_dtypes("number")).abs().max().max())}
    assert len(checks) == 5
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory outside the collection")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--plots", action="store_true", help="Also render Figure 5 (requires matplotlib)")
    args = parser.parse_args()
    out = args.output.resolve()
    if not __debug__:
        parser.error("Use Python with assertions enabled (no -O).")
    if not (S2 / "run.py").is_file():
        parser.error("Place Data_S1 and Data_S2 in the same directory.")
    if out.exists() or ROOT in out.parents:
        parser.error("Provide a new output directory outside the collection.")
    from pertrank_decisions.engine import fixed_target_engine  # import before creating the output
    out.mkdir(parents=True)
    env = os.environ.copy()
    env["PERTRANK_DEPTH_WORKERS"] = str(args.workers)

    def call(name, *params):
        print("Depth replay:", name, flush=True)
        subprocess.run([sys.executable, "-B", str(HERE / name), *map(str, params)], env=env, check=True)

    call("channels.py", S2, out / "channels_full")
    call("budget.py", S2, out / "budgets")
    call("review_shuffle.py", S2, out / "shuffle")
    call("summary.py", out)
    call("intervals.py", out)
    tables = check(out)
    if args.plots:
        call("draw.py", out, "--results", out)
    receipt = {"matched_recipients": True, "post_hoc": True, "reference_tables": tables,
               "paired_pilots_at_budget_30": 384, "fixed_budget_panel_settings": 8,
               "depth_permutations_per_pilot": 32, "figure_5": bool(args.plots)}
    (out / "depth_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Depth replay verified:", len(tables), "tables.", flush=True)


if __name__ == "__main__":
    main()
