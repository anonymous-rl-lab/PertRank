#!/usr/bin/env python3
"""Reproduce the PRW v48 paper from the inputs distributed with this repository."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from analysis.recovery import check as check_recovery

ROOT = Path(__file__).resolve().parent
FULL_ARCHIVE_SHA256 = "cfdf7711febebd6799a11f820f8a9f19cdf37b67c6198c2b230681da1bc3f873"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked_files():
    files = []
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing file or SHA-256 mismatch: {name}")
        files.append(Path(name))
    return files


def check_vip():
    """Check Note S1 against the retained original VIP result record."""
    vip = json.loads((ROOT / "Single_stage/vip_result.json").read_text())
    contrast = vip["tests"]["exp"]["A5_w0y_minus_raw"]
    if vip["n_candidates"] != 719 or round(100 * contrast["diff"], 3) != 2.526:
        raise ValueError("Note S1 VIP expected-membership result differs from the archived contrast.")
    return {"source": "retained VIP result record", "candidates": vip["n_candidates"],
            "Euclidean_minus_unweighted_P_at_25": contrast["diff"]}


def execute(work, script, *args, to=None):
    env = dict(os.environ)
    env.update({key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    env.update(PYTHONPATH=str(work / "Data_S2"), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    with (to.open("w", encoding="utf-8") if to else open(os.devnull, "w")) as file:
        subprocess.run([sys.executable, "-B", str(work / script), *map(str, args)],
                       cwd=work, env=env, stdout=file if to else None, check=True)


def prepare(work, members):
    work.mkdir()
    for name in members:
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    shutil.copyfile(ROOT / "SHA256SUMS.txt", work / "SHA256SUMS.txt")
    if (work / "Data_S1/prepare.py").is_file():
        execute(work, "Data_S1/prepare.py", work)
    execute(work, "Single_stage/prepare.py", work)
    execute(work, "Data_S2/unpack_reservoirs.py", work / "Data_S2")


def paper_checks(work, output, paper, figures=None):
    cmd = ["--root", work]
    if paper:
        cmd.extend(["--paper", paper])
    if figures:
        cmd.extend(["--figures", figures])
    execute(work, "publication/check.py", *cmd, to=output / "publication_checks.json")


def run_full(work, out, workers):
    execute(work, "Figure_source/render.py", out / "figures", "--from-plots", out / "journal/plots")
    capture = Path("Data_S1/source_data/v35/capture")
    for stage in ("smoke", "full"):
        execute(work, capture / "run_capture_sensitivity.py", "--root", work / "Data_S2",
                "--stage", stage, "--workers", workers, "--out", out / "recovery")
    check_recovery(work / capture, out / "recovery")
    execute(work, "Single_stage/run.py", work, out / "single_stage")
    execute(work, "analysis/external_rna/score_four_arm.py", "--out", out / "external_rna")
    execute(work, "analysis/check_rankings.py", work, out / "external_rna/summary.json", out / "rankings.json")


def run_historical(work, out, archive):
    prefix = "PRW/Single_stage/PertRank/"
    with tempfile.TemporaryDirectory(dir=out) as temp:
        dest = Path(temp)
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                if entry.filename.startswith(prefix) and not entry.is_dir():
                    path = dest / entry.filename[len(prefix):]
                    if not path.resolve().is_relative_to(dest):
                        raise ValueError("Unexpected path in archival input.")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(entry) as source, path.open("wb") as target:
                        shutil.copyfileobj(source, target)
        execute(work, dest / "reproduce.py", "--output-dir", out / "upstream", "--keep-going")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", help="New results directory outside the repository")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Check the distributed SHA-256 manifest")
    mode.add_argument("--prepare-only", action="store_true", help="Keep an expanded, verified scientific input tree")
    mode.add_argument("--quick", action="store_true", help="Run the joint numerical replay and paper-value checks")
    mode.add_argument("--strict-upstream", action="store_true", help="Follow the full replay with the original historical workflows")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    cli.add_argument("--paper", type=Path, help="Also compare against the supplied v48 manuscript source ZIP")
    cli.add_argument("--upstream-archive", type=Path, help="Original full v45 archive for the optional historical replay")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run Python without -O to enable the numerical assertions.")
    if args.paper:
        args.paper = args.paper.resolve()
        if not args.paper.is_file() or args.verify_only or args.prepare_only:
            cli.error("--paper requires a v48 paper ZIP and a numerical replay.")
    if args.upstream_archive and not args.strict_upstream:
        cli.error("--upstream-archive applies to --strict-upstream.")
    if args.strict_upstream:
        path = args.upstream_archive
        if path is None and os.environ.get("PRW_V45_ARCHIVE"):
            path = Path(os.environ["PRW_V45_ARCHIVE"])
        if not path or not path.is_file() or sha256(path) != FULL_ARCHIVE_SHA256:
            cli.error("Provide the original v45 full archive with --upstream-archive or PRW_V45_ARCHIVE. See README.")
        args.upstream_archive = path.resolve()
    files = checked_files()
    vip = check_vip()
    if args.verify_only:
        print(f"Verified {len(files)} distributed files and the 719-candidate VIP result.")
        return
    if not args.output:
        cli.error("Provide a new output directory.")
    out = args.output.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        cli.error("Use a new output directory outside the repository.")
    out.mkdir(parents=True)
    if args.prepare_only:
        prepare(out / "PRW", files)
        print("Prepared inputs in", out / "PRW")
        return
    with tempfile.TemporaryDirectory(prefix=".prw-", dir=out) as temp:
        work = Path(temp) / "PRW"
        prepare(work, files)
        extra = [] if args.quick else ["--fixed", "--plots"]
        execute(work, "Data_S1/reproduce.py", out / "journal", "--workers", args.workers, *extra)
        if not args.quick:
            run_full(work, out, args.workers)
        figures = None if args.quick else out / "figures/LaTeX/figures"
        paper_checks(work, out, args.paper, figures)
        report = {"publication_status": "PASS", "mode": "quick" if args.quick else "full",
                  "verified_distributed_files": len(files), "VIP": vip, "joint_results": "journal/receipt.json",
                  "publication_checks": "publication_checks.json"}
        if not args.quick:
            report.update(rankings="rankings.json", native_scoring="single_stage/native_scoring.json",
                          programs="single_stage/programs/REPORT.json", observed_abundance="recovery/full",
                          figures="figures")
        (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.strict_upstream:
            run_historical(work, out, args.upstream_archive)
    print("Publication checks passed.", out / "receipt.json", flush=True)


if __name__ == "__main__":
    main()
