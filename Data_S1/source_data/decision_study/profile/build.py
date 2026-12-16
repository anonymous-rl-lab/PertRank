"""Reproduce post hoc profile-allocation contrasts and conditional diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd

K = 25
PILOT = 10
EXTRA = 20
BOOTSTRAP_SEED = 2026121537
DRAWS = 10_000
PAIRS = [
    ("BA", "Uniform"), ("wM", "Uniform"), ("wM", "aI"), ("wM", "aM"),
    ("wI", "aI"), ("wM", "wI"), ("BA", "wM"), ("aM", "aI")
]


def quota_bounds(x, selected, groups, allocate):
    """Pairwise upper bound for random five-gene subsets; turnover for fixed groups."""
    n, size = x.shape
    m = selected.sum()
    q = groups.shape[1]
    mu = x.mean(axis=1)
    gap = mu[selected, None] - mu[None, ~selected]
    assert gap.min() > 0  # Strict full-panel cutoff
    cov = np.cov(x, ddof=1)
    d = cov.diagonal()
    var = np.maximum(0, d[selected, None] + d[None, ~selected] - 2*cov[selected][:, ~selected])
    v = (1/q - 1/size)*var
    B = (v/(gap**2 + v)).sum()
    upper = min(m, n-m, B, B**.5)
    turnover = np.mean([sum((allocate(x[:, ids].mean(axis=1)) > 0) & ~selected)
                        for ids in groups])
    return dict(N=n, m=m, Q=q, B=B, upper_frac=upper/m, fixed_partition_replaced=turnover/m)


def run_screen(job):
    root, modules, data2, pi, si = job
    sys.path[:0] = [str(root/"engine"), str(modules), str(data2/"analysis")]
    import fixed_target_engine as engine
    import replay as policies
    import assignment as maps

    pid, cache, loc, count = maps.PANELS[pi]
    src = maps.SOURCES[si]
    panel = engine.online_from_npz(root/cache/src/"genes_online.npz")
    panel.validate(K)
    n, pool, size = panel.readouts.shape
    m = max(round(.4*n), K+5)
    assert size == 50 and panel.G == 1000
    groups = policies.grouped(panel, 5)
    assert (~panel.eligibility).sum(axis=1).max() < 5  # Common recipient pool at Q=5
    folder = root/loc/(src+"__genes__b30")
    calibrations = json.loads((folder/"calibration.json").read_text(encoding="utf-8"))
    assert [c["repeat"] for c in calibrations] == list(range(count))
    stored = pd.read_csv(folder/"results.csv").set_index(["repeat", "method"])
    arms = pd.read_csv(modules/"results/inputs.csv")
    arms = arms.loc[(arms.panel == pid) & (arms.source == src) & (arms.width == 50)]
    arms = arms.set_index(["repeat", "arm"], verify_integrity=True)
    records, bounds, checks = [], [], []
    ref = None

    def allocate(priority):
        return engine.balanced_active_allocation(priority, EXTRA*n, m, pool-PILOT,
                                                 panel.candidate_ids)

    for cal in calibrations:
        r, beta = cal["repeat"], cal["beta"]
        allocated, lookup, _ = maps.prepare_scores(engine, panel, cal, pi, si)
        rng = np.random.default_rng(cal["seed"])
        order = np.array([rng.permutation(pool) for _ in range(n)])
        assert engine.array_hash(order[:, :PILOT]) == cal["pilot_hash"]
        pilot = engine.stats_from_subsets(panel, order[:, :PILOT])
        wM = engine.compute_pertrank_weights(pilot, panel, beta)
        wI = engine.compute_pertrank_weights(pilot, panel, 0.)
        aI = pilot.m2
        aM = aI - beta*(pilot.projection_mean**2).sum(axis=1)/panel.G
        additions = dict(Uniform=allocated[1], BA=allocated[0], aI=allocate(aI),
                         aM=allocate(aM), wI=allocate(wI), wM=allocate(wM))
        for key, y in additions.items():
            if key != "Uniform":
                assert np.array_equal(np.sort(y), np.sort(allocated[0]))

        # Reconstruct the denominator independently of the returned clipped weight.
        noise = (pilot.vbar / pilot.counts + panel.trC / (panel.G * panel.n_ctrl_online)
                 - beta / panel.G * (pilot.projection_variance.sum(axis=1) / pilot.counts
                                     + panel.lamC.sum() / panel.n_ctrl_online))
        assert aM.min() > 1e-15 and noise.min() > 0
        ratio = aM / noise
        rank = np.argsort(-wM, kind="stable")
        gap = wM[rank[m-1]] - wM[rank[m]]
        assert gap > 0 and wM[rank[m-1]] > 0
        same_order = np.array_equal(rank[:m], np.argsort(-ratio, kind="stable")[:m])
        same_depths = np.array_equal(additions["wM"], allocate(ratio))
        assert same_order and same_depths
        checks.append(dict(panel=pid, source=src, repeat=r, recipients=m, beta=beta,
                           min_energy=aM.min(), min_noise=noise.min(),
                           last_weight=wM[rank[m-1]], cutoff_gap=gap,
                           same_recipient_order=same_order, same_allocation=same_depths))

        # For the width diagnostic, remove the common normalization from BA priorities.
        parts = policies.factors(panel, pilot, wM, min(round(EXTRA*n/m), pool-PILOT))
        x = (.25 + .75*wM[:, None])*parts[-1]
        selected = allocated[0] > 0
        assert selected.sum() == m and np.array_equal(allocate(x.mean(axis=1)), allocated[0])
        bounds.append(dict(panel=pid, source=src, repeat=r,
                           **quota_bounds(x, selected, groups, allocate)))

        # Use each policy's own candidate-specific prefixes with common G scoring.
        distinct = np.unique(allocated)
        scores = {key: lookup[np.searchsorted(distinct, y), np.arange(n)]
                  for key, y in additions.items()}
        if r == 0:
            for key, y in additions.items():
                subsets = [z[:PILOT+inc] for z, inc in zip(order, y)]
                direct = maps.fixed_scores(engine, panel, subsets, beta)
                assert np.array_equal(direct, scores[key])

        if ref is None:
            ref = engine.reference_from_npz(root/cache/src/"genes_reference.npz")
            assert (ref.query_ids, ref.candidate_ids) == (panel.query_ids, panel.candidate_ids)
            truth = engine.bidirectional_memberships(ref.readouts, K, panel.eligibility)
            signed = np.stack((ref.readouts.T, -ref.readouts.T), axis=1)
            effect = signed/np.sqrt(panel.ctrl_variance[:, None, None])
        for key, s in scores.items():
            hits = engine.bidirectional_memberships(s, K, panel.eligibility)
            precision = np.mean(np.sum(hits*truth, axis=2)/K)
            response = np.mean(np.sum(hits*effect, axis=2)/K)
            if key in ("BA", "Uniform", "wM"):
                z = arms.loc[r, "Reliability" if key == "wM" else key]
                # Targeted arms store one row per query group; Uniform stores a vector.
                matrix = additions[key] if key == "Uniform" else additions[key][None, :]
                assert engine.array_hash(matrix) == z.allocation_hash
                assert abs(precision-z.p25) < 1e-12
            if key in ("BA", "Uniform"):
                z = stored.loc[r, "BA_GeomA_GeomS" if key == "BA" else "Unif_PR_samepilot"]
                assert abs(response-z.response_utility) < 1e-12
            records.append(dict(panel=pid, source=src, repeat=r, allocation=key,
                                beta=beta, p25=precision, response=response))
    print(pid, src, count, "paired inputs", flush=True)
    return records, bounds, checks

def summarize(inputs, interaction=False):
    """Paired resampling within each screen; equal screen weights."""
    rows = []
    for panel, group in inputs.groupby("panel"):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        keys = ["source", "repeat", "allocation"]
        wide = group.set_index(keys)[["p25", "response"]].unstack("allocation")
        assert not wide.isnull().any().any()
        draws = [rng.integers(len(a), size=(DRAWS, len(a)))
                 for _, a in wide.groupby(level="source")]
        for metric, mult in [("p25", 100), ("response", 1)]:
            h = wide[metric]
            if interaction:
                deltas = {"(wM-wI)-(aM-aI)": ((h.wM-h.wI) - (h.aM-h.aI))*mult}
            else:
                deltas = {i+"-"+j: (h[i]-h[j])*mult for i, j in PAIRS}
            for contrast, ds in deltas.items():
                by_source = ds.groupby(level="source")
                boot = np.mean([a.to_numpy()[idx].mean(1)
                                for (_, a), idx in zip(by_source, draws)], axis=0)
                means = by_source.mean()
                rows.append(dict(panel=panel, metric=metric, contrast=contrast,
                                 point=means.mean(), lo=np.quantile(boot, .025),
                                 hi=np.quantile(boot, .975), **means.to_dict()))
    return pd.DataFrame(rows)


def program_contrasts(source):
    data = pd.read_csv(source/"programs/method_list_scores.csv")
    keys = ["cell_line", "culture_fold", "program", "query_direction"]
    t = data.pivot(index=keys, columns="arm", values="utility")
    assert len(t) == 72 and not t.isnull().any().any()
    for key in ["raw", "ash"]:
        t[key] = t[key+"_wM"] - t[key+"_w0"]
    t["inter"] = t.ash - t.raw
    t["app"] = t.raw_wM - t.ash_one
    info = t[["raw", "ash", "inter", "app"]]
    rows = []

    def add(s, scope, group):
        rows.append(dict(scope=scope, group=group, n=len(s), **s.mean().to_dict()))

    add(info, "overall", "all")
    for key in ["culture_fold", "program", "cell_line"]:
        for k, v in info.groupby(key):
            add(v, "by_"+key, k)
            if key != "culture_fold":
                add(info.drop(index=k, level=key), "omit_"+key, k)
    return pd.DataFrame(rows)


def d4_increments(source):
    rows = []
    for state in ("Rest", "Stim8hr"):
        with np.load(source/"v35/native_baselines/rvalues_comparison"/("D4_"+state+"_scores.npz")) as f:
            assert list(f["method_names"][1:3]) == ["Euclidean", "PertRank"]
            score = f["scores"]
            assert score.shape[0] == 5 and score.shape[2] == 300
            for rep, delta in enumerate(100*(score[:, 2]-score[:, 1]).mean(1)):
                rows.append(dict(state=state, input=rep+1, G_minus_E_pp=delta))
    return pd.DataFrame(rows)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain numerical checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    source = args.source_data.resolve()
    modules = source/"decision_study/allocation"
    data2 = source.parent.parent/"Data_S2"
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        runpy.run_path(str(data2/"run.py"))["restore"](root)
        tasks = [(root, modules, data2, p, s) for p in range(2) for s in range(4)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(run_screen, tasks))
    inputs = pd.DataFrame([v for records, _, _ in results for v in records])
    bounds = pd.DataFrame([v for _, rows, _ in results for v in rows])
    checks = pd.DataFrame([v for _, _, check in results for v in check])
    assert len(checks) == 384
    checks.to_csv(dest/"priority_order.csv", index=False)
    assert len(inputs) == 384*6 and len(bounds) == 384
    inputs.to_csv(dest/"allocations.csv", index=False)
    bounds.to_csv(dest/"s15.csv", index=False)
    summarize(inputs).to_csv(dest/"paired.csv", index=False)
    # The follow-up factorial contrast uses the exported input table.
    summarize(pd.read_csv(dest/"allocations.csv"), interaction=True).to_csv(
        dest/"interaction.csv", index=False)
    by_source = pd.read_csv(dest/"s15.csv").groupby(["panel", "source"])
    by_source[["upper_frac", "fixed_partition_replaced"]].mean().to_csv(dest/"s15_by_source.csv")
    program_contrasts(source).to_csv(dest/"program.csv", index=False)
    d4_increments(source).to_csv(dest/"D4.csv", index=False)


if __name__ == "__main__":
    main()

