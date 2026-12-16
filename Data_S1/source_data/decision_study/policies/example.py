"""Replay the two allocation policies on one archived P1 input (RPE1, repeat 0)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pertrank_decisions import PertRankModel
from pertrank_decisions.engine import fixed_target_engine as engine


def pilot_reliability(context):
    """Prioritize by fitted weight alone, using the native BA quota and tie rule."""
    eligible = context.state.eligibility.any(axis=1)
    if eligible.sum() < context.active_count:
        raise ValueError("Not enough eligible recipients for the requested quota.")
    priority = np.where(eligible, context.weights, -np.inf)
    return engine.balanced_active_allocation(
        priority, context.total, context.active_count, context.cap, context.candidate_ids
    )


def check(condition, label):
    if not condition:
        raise ValueError("Replay mismatch: " + label)


def replay(data_s2):
    cache = data_s2 / "caches/RPE1"
    archive = data_s2 / "baseline_confirmation/RPE1__genes__b30"
    panel = engine.online_from_npz(cache / "genes_online.npz")
    cal = json.loads((archive / "calibration.json").read_text())[0]
    n, pool, q = panel.readouts.shape
    rng = np.random.default_rng(cal["seed"])
    order = np.stack([rng.permutation(pool) for _ in range(n)])
    check(engine.array_hash(order) == cal["sample_hash"], "pilot and pool order")
    model = PertRankModel(k=25)
    pilot = model.pilot(panel, order[:, :10], beta=cal["beta"])
    budget = dict(total=20*n, cap=pool-10, weighting="G")
    depth = {
        "Reliability": model.allocate(pilot, policy=pilot_reliability, **budget),
        "BA": model.allocate(pilot, policy="BA", **budget),
    }
    np.testing.assert_array_equal(np.sort(depth["Reliability"]), np.sort(depth["BA"]))

    ranked = {}
    for arm, add in depth.items():
        samples = [row[:10+x] for row, x in zip(order, add)]
        final = model.refit(pilot, panel, samples, allocation=add)
        np.testing.assert_array_equal(final.stats.counts, 10 + add)
        ranked[arm] = model.rank(final, weighting="G")

    # Neither the reference nor the archived outcomes inform either decision.
    reference = engine.reference_from_npz(cache / "genes_reference.npz")
    study = Path(__file__).resolve().parents[1]
    with (study / "allocation/results/inputs.csv").open(newline="") as f:
        rows = {r["arm"]: r for r in csv.DictReader(f)
                if (r["panel"], r["source"], r["repeat"], r["width"]) == ("P1", "RPE1", "0", "50")}
    with (archive / "results.csv").open(newline="") as f:
        ba = next(r for r in csv.DictReader(f)
                  if r["repeat"] == "0" and r["method"] == "BA_GeomA_GeomS")
    check(engine.array_hash(ranked["BA"].scores) == ba["prediction_hash"], "BA scores")
    check(engine.array_hash(depth["BA"]) == ba["allocation_hash"], "BA counts")
    results = {}
    for arm, add in depth.items():
        row = rows[arm]
        digest = engine.array_hash(add[None, :])  # one query group by n candidates
        check(digest == row["allocation_hash"], arm + " assignments")
        check(np.count_nonzero(add) == int(row["active"]), arm + " quota")
        check(add.sum() == budget["total"], arm + " budget")
        ev = model.evaluate(ranked[arm], reference)
        check(abs(ev.p_at_k - float(row["p25"])) < 1e-12, arm + " P@25")
        if arm == "BA":
            check(abs(ev.utility - float(ba["response_utility"])) < 1e-12, "BA utility")
        results[arm] = dict(p_at_25=ev.p_at_k, response_utility=ev.utility,
                            assignment_sha256=digest, scores_sha256=engine.array_hash(ranked[arm].scores))
    overlap = np.count_nonzero((depth["BA"] > 0) & (depth["Reliability"] > 0))
    return dict(status="PASS", source="RPE1", panel="P1", repeat=0, candidates=n,
                queries=q, pilot_per_candidate=10, beta=pilot.beta, budget=budget["total"],
                recipients=int(np.count_nonzero(depth["BA"])), shared_recipients=int(overlap),
                policies=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_s2", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    report = json.dumps(replay(args.data_s2), indent=2, allow_nan=False)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(report + "\n", encoding="utf-8")
    print(report)
