"""Internal runner: record local inputs read while rendering a figure."""
from pathlib import Path
import argparse
import json
import importlib.util
import os
import runpy
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('script', type=Path)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    inputs = set()
    def record(event, arguments):
        if event != 'open':
            return
        path, mode, flags = arguments
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        if isinstance(mode, str) and any(c in mode for c in 'wax+'):
            return
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR):
            return
        p = Path(os.fsdecode(path)).resolve()
        if root in p.parents:
            if p.suffix == '.pyc':
                try:
                    p = Path(importlib.util.source_from_cache(str(p)))
                except ValueError:
                    return
            if p.is_file():
                inputs.add(str(p.relative_to(root)))
    sys.addaudithook(record)
    sys.argv = [str(args.script), *args.arguments]
    sys.path.insert(0, str(args.script.resolve().parent))
    sys.path.insert(1, str(root))
    runpy.run_path(str(args.script), run_name='__main__')
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(sorted(inputs), indent=2)+'\n')
