"""Replay the B=30, K=25 four-arm allocation contrasts from the original fixed panels."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def restore(dest):
    records = json.loads((ROOT / "original_files.json").read_text(encoding="utf-8"))
    for name, row in records.items():
        if any(Path(s).is_absolute() or ".." in Path(s).parts for s in [name, row.get("base", name)]):
            raise ValueError("Invalid path in original file index")
        if "base" in row:
            base = (ROOT / row["base"]).read_bytes()
            part = (ROOT / (name + ".delta")).read_bytes()
            if digest(part) != row["delta_sha256"]:
                raise ValueError("Delta checksum failed: " + name)
            data = bytearray()
            last = 0
            for pos, start, count in row["blocks"]:
                data.extend(part[last:pos])
                data.extend(base[start:start + count])
                last = pos
            data.extend(part[last:])
        elif name == "engine/fixed_target_engine.py":
            # One canonical source; preserve the original archive checksum.
            data = (ROOT / 'pertrank_decisions/engine/fixed_target_engine.py').read_bytes()
        else:
            data = (ROOT / name).read_bytes()
        if len(data) != row["bytes"] or digest(data) != row["sha256"]:
            raise ValueError("Original file checksum failed: " + name)
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(f"Verified and restored {len(records)} original files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new output directory, outside this package")
    parser.add_argument("--verify",choices=("quick","full"),help="Additionally check the shared interface against archived predictions.")
    parser.add_argument("--workers", type=int, choices=range(1,5), default=4,
                        help="Number of workers for random assignment replay (default 4).")
    args = parser.parse_args()
    try:
        import pertrank_decisions
    except ImportError as exc:
        parser.error(f"{exc}. Install the pinned dependencies listed in the repository README.")
    out = args.output.resolve()
    if out == ROOT or ROOT in out.parents or out.exists():
        parser.error("Choose a new directory outside the fixed package.")
    out.mkdir(parents=True)
    with TemporaryDirectory(dir=out, prefix="inputs-") as tmp:
        restore(Path(tmp))
        if args.verify:
            opts = ["--quick"] if args.verify == "quick" else []
            subprocess.run([sys.executable, "-E", "-B", str(ROOT/"verify_architecture.py"),
                            tmp, str(out), *opts], check=True)
        for file in ["fixed_seats.py", "fixed_intervals.py", "reversal.py", "assignment.py"]:
            opts = ["--workers", str(args.workers)] if file == "assignment.py" else []
            subprocess.run([sys.executable, "-E", "-B", str(ROOT / "analysis" / file),
                            tmp, str(out), *opts], check=True)


if __name__ == "__main__":
    main()
