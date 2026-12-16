"""Verify retained native matrices and cutoff scores against an extracted v45 archive."""
import argparse
from pathlib import Path
import numpy as np
from prepare import PREFIX


def checked_scores(file, scores, mask, valid, k):
    rows = np.where(mask, -np.inf, scores).reshape(-1, scores.shape[-1])
    active = valid.ravel()
    expected = np.zeros(rows.shape, dtype=bool)
    cut = np.partition(rows[active], -k, axis=-1)[:, -k, None]
    expected[active] = rows[active] >= cut
    r, c = np.nonzero(expected)
    with np.load(file, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["offsets"], np.r_[0, expected.sum(1).cumsum()])
        np.testing.assert_array_equal(stored["indices"], c)
        if rows[r, c].tobytes() != stored["cutoff_scores"].tobytes():
            raise ValueError(f"Retained native score bytes differ from v45 in {file.name}")
    return len(c)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("full_root", type=Path, help="Directory PRW/ from the expanded v45 archive")
    cli.add_argument("work_tree", type=Path, help="Directory populated by Single_stage/prepare.py")
    args = cli.parse_args()
    full = args.full_root / PREFIX
    compact = args.work_tree / PREFIX
    totals = {"full_grid_arrays": 0, "retained_cutoff_scores": 0}
    for source in (compact / "native_preparation").rglob("*.npz"):
        with np.load(source) as kept, np.load(full / source.relative_to(compact)) as original:
            for key in kept.files:
                x, y = kept[key], original[key]
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    raise ValueError(f"Changed original matrix: {source.name} / {key}")
                totals["full_grid_arrays"] += 1
    mix = "mixscale_sensitivity"
    with np.load(full / mix / "native_outputs_and_query_scores.npz") as z:
        names = [k for k in z.files if k.startswith("output_")] + ["reference"]
        for key in names:
            x = z[key]
            own = np.arange(len(x))[:, None] == z["own_query_index"][None, :]
            signed = np.stack([x, -x], axis=1).reshape(-1, x.shape[-1])
            mask = np.repeat(own, 2, axis=0)
            stored = compact / mix / (key.removeprefix("output_") + ".npz")
            totals["retained_cutoff_scores"] += checked_scores(stored, signed, mask, np.ones(len(signed), bool), 25)
    for stored in sorted((compact / "rvalues_comparison").glob("*_fit.npz")):
        task = stored.name.removesuffix("_fit.npz")
        base = full / "native_preparation/native_rvalues/data/inputs"
        with np.load(base / f"{task}.npz") as panel, np.load(full / "rvalues_comparison" / f"{task}_scores.npz") as z:
            totals["retained_cutoff_scores"] += checked_scores(
                stored, z["native_nonparametric_scores"], np.tile(panel["own_mask"], (2, 1)),
                z["native_direction_valid"], int(panel["K"]))
    print(totals)


if __name__ == "__main__":
    main()
