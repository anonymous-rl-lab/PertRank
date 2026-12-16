"""Run native baseline scoring and both core program experiments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from native import replay
from prepare import PREFIX

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work_tree", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run with Python assertions enabled.")
    if not (args.work_tree / PREFIX / "membership_hashes.json").is_file():
        cli.error("Prepare the publication inputs before running this component.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    replay(args.work_tree / PREFIX, out / "native_scoring.json")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(HERE / "program/run.py"), "core", "--out", str(out / "programs")],
                   check=True, env=env)
