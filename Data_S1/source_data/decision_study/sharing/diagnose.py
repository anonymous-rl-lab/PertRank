"""Pilot-only priority dispersion and recipient-set overlap under fixed query sharing."""
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
ALLOC = HERE.parent / "allocation"
sys.path.insert(0, str(ALLOC))
from replay import grouped, directed, factors, ARMS, K  # also limits BLAS threads

import numpy as np
import pandas as pd

WIDTHS = (50, 5, 1)
PANEL = (("P1", "caches", "baseline_confirmation", 32),
         ("P2", "validation_caches", "new_target_validation/original", 64))
SOURCES = ("RPE1", "K562_essential", "Jurkat", "HepG2")
IDX = {arm: ARMS[2:].index(arm) for arm in ("BA", "No-position", "Reliability")}
METRICS = ["relative_ms", "srs_expectation", "overlap_BA50", "overlap_same_rule50",
           "overlap_reliability", "overlap_BA"]


def overlap(sets, other, m):
    return float((sets & other).sum(axis=-1).mean() / m)


def analyze(e, root, record, names):
    for pid, cache, loc, nrep in PANEL:
        for src in SOURCES:
            p = e.online_from_npz(root / cache / src / "genes_online.npz")
            p.validate(K)
            n, pool, qcount = p.readouts.shape
            assert qcount == 50
            m = max(round(.4 * n), K + 5)
            b = min(round(20 * n / m), pool - 10)
            folder = root / loc / (src + "__genes__b30")
            cals = json.loads((folder / "calibration.json").read_text())
            assert sorted(c["repeat"] for c in cals) == list(range(nrep))
            ix = {q: grouped(p, q) for q in WIDTHS}
            assert [p.query_ids[j] for j in ix[5].ravel()] == names.loc[names.panel == pid, "gene"].tolist()
            for cal in cals:
                rep = cal["repeat"]
                rng = np.random.default_rng(cal["seed"])
                pilot = np.array([rng.permutation(pool)[:10] for _ in range(n)])
                assert e.array_hash(pilot) == cal["pilot_hash"]
                stats = e.stats_from_subsets(p, pilot)
                w = e.compute_pertrank_weights(stats, p, cal["beta"])
                parts = factors(p, stats, w, b)
                active = {}
                # Exact directed allocation and tie rule, including singleton eligibility.
                for q in WIDTHS:
                    depth, frac, _ = directed(e, p, parts, w, ix[q], m, pool - 10)
                    active[q] = depth > 0
                    assert np.all(active[q].sum(axis=-1) == m)
                    for name, i in IDX.items():
                        row = record.loc[(pid, src, rep, q, name)]
                        assert row.allocation_hash == e.array_hash(depth[i])
                        assert row.beta == cal["beta"] and row.active == m
                        assert abs(frac[i].mean() - row.overlap_with_BA) < 1e-12
                for name in ("BA", "No-position"):
                    i = IDX[name]
                    # Remove group-wise positive normalizers, which do not affect rank.
                    x = (.25 + .75 * w[:, None]) * parts[i]
                    assert np.isfinite(x).all() and not x[~p.eligibility].any()
                    center = x.mean(axis=1, keepdims=True)
                    baseline = np.mean((x - center)**2)
                    assert baseline > 0
                    for q in WIDTHS:
                        a = active[q][i]
                        means = center if q == 50 else x[:, ix[q]].mean(axis=2)
                        np.testing.assert_allclose(means.mean(axis=1), center[:, 0], rtol=1e-12, atol=1e-14)
                        ratio = np.mean((means - center)**2) / baseline
                        assert 0 <= ratio <= 1 + 1e-12
                        if q == 1:
                            assert abs(ratio - 1) < 1e-12
                        yield dict(panel=pid, source=src, repeat=rep, rule=name, width=q,
                                   relative_ms=ratio, srs_expectation=(50 - q) / (49 * q),
                                   overlap_BA50=overlap(a, active[50][IDX["BA"]], m),
                                   overlap_same_rule50=overlap(a, active[50][i], m),
                                   overlap_reliability=overlap(a, active[q][IDX["Reliability"]], m),
                                   overlap_BA=overlap(a, active[q][IDX["BA"]], m))
            print(pid, src, nrep, "pilot inputs verified", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep allocation checks active")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored_data_s2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.restored_data_s2.resolve()
    sys.path.insert(0, str(root / "engine"))
    import fixed_target_engine as e
    index = ["panel", "source", "repeat", "width", "arm"]
    rec = pd.read_csv(ALLOC / "results/inputs.csv",
                      usecols=index + ["allocation_hash", "active", "beta", "overlap_with_BA"])
    names = pd.read_csv(ALLOC / "results/groups.csv")
    rec = rec.set_index(index, verify_integrity=True).sort_index()
    rows = pd.DataFrame(analyze(e, root, rec, names))
    keys = ["panel", "source", "rule", "width"]
    assert len(rows) == 384 * 3 * 2 and not rows.duplicated(keys + ["repeat"]).any()
    by_source = rows.groupby(keys)[METRICS].mean().reset_index()
    pooled = by_source.groupby(["panel", "rule", "width"])[METRICS].mean().reset_index()
    pooled["source"] = "ALL"
    summary = pd.concat([by_source, pooled], ignore_index=True).sort_values(keys)
    # These identities check the width-specific recipient denominators.
    ref = pd.read_csv(ALLOC / "results/recipients.csv").set_index(["panel", "width", "arm"])
    for r in pooled.itertuples():
        target = r.overlap_reliability if r.rule == "BA" else r.overlap_BA
        arm = "Reliability" if r.rule == "BA" else "No-position"
        assert abs(target - ref.loc[(r.panel, r.width, arm), "overlap_with_BA"]) < 1e-10
    args.output.mkdir(parents=True, exist_ok=True)
    for f, df in [("scores", rows), ("summary", summary)]:
        df.to_csv(args.output / (f + ".csv"), index=False, float_format="%.12g", lineterminator="\n")
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
