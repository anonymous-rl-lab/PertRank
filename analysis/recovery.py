"""Validate both abundance-based tables and decisions using the v45 numerical tolerances."""
import csv
import json

def compare_values(a, b, label):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise ValueError(f"Fields differ in {label}")
        for key in a:
            compare_values(a[key], b[key], label)
    elif isinstance(a, list) and isinstance(b, list):
        compare_rows(a, b, label)
    elif a != b:
        import math
        try:
            equal = math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12)
        except (ValueError, TypeError):
            equal = False
        if not equal:
            raise ValueError(f"Mismatch in {label}: {a!r} vs {b!r}")


def compare_rows(original, rebuilt, filename):
    for a, b in zip(original, rebuilt, strict=True):
        compare_values(a, b, filename)


def check(archived, rebuilt):
    for filename in ("full/all_repeats.csv", "full/summary.csv"):
        with (archived / filename).open() as original, (rebuilt / filename).open() as current:
            compare_rows(csv.reader(original), csv.reader(current), filename)
    for filename in ("smoke/gate.json", "full/checks.json"):
        compare_values(json.loads((archived / filename).read_text()), json.loads((rebuilt / filename).read_text()), filename)
