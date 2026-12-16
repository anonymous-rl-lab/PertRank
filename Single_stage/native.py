"""Score the retained native predictions with the publication boundary-tie rule."""
import hashlib
import json
from pathlib import Path
import numpy as np


def compare(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} versus {expected.shape}")
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    absolute = np.abs(actual - expected)
    return float(np.nanmax(absolute)) if np.isfinite(absolute).any() else 0.0


def memberships(path, eligible, valid, k, expected_hash):
    """Use every original score at or above the Kth eligible score, including ties."""
    shape = (*valid.shape, eligible.shape[-1])
    masks = np.broadcast_to(eligible, shape).reshape(-1, shape[-1])
    with np.load(path, allow_pickle=False) as f:
        offsets = f["offsets"].astype(np.int64)
        candidate = f["indices"]
        retained = f["cutoff_scores"]
    if offsets.shape != (masks.shape[0] + 1,) or offsets[0] or offsets[-1] != len(retained):
        raise ValueError(f"Invalid score offsets in {path}")
    sizes = np.diff(offsets)
    valid_rows = valid.ravel()
    if np.any(sizes[valid_rows] < k) or np.any(sizes[~valid_rows] != 0):
        raise ValueError(f"Invalid valid-row counts in {path}")
    row = np.repeat(np.arange(len(sizes)), sizes)
    if not masks[row, candidate].all() or not np.isfinite(retained).all():
        raise ValueError(f"Ineligible candidate or invalid native score in {path}")
    dense = np.full(masks.shape, -np.inf)
    dense[row, candidate] = retained
    predictions = np.full(masks.shape, np.nan)
    valid_scores = dense[valid_rows]
    cut = np.partition(valid_scores, -k, axis=1)[:, -k, None]
    higher = valid_scores > cut
    tied = valid_scores == cut
    p = higher + tied * ((k - higher.sum(1)) / tied.sum(1))[:, None]
    np.testing.assert_allclose(p.sum(1), k, rtol=0, atol=1e-12)
    predictions[valid_rows] = p
    if hashlib.sha256(predictions.tobytes()).hexdigest() != expected_hash:
        raise ValueError(f"Memberships differ from the v45 full-score replay in {path}")
    return predictions.reshape(shape)


def mixscale(root, hashes):
    directory = root / "mixscale_sensitivity"
    result = json.loads((directory / "RESULTS.json").read_text())
    with np.load(directory / "design.npz") as design:
        blocks = design["blocks"]
        query_of_target = design["own_query_index"]
    nq = len(blocks)
    eligible = np.repeat(np.arange(nq), 2)[:, None] != query_of_target[None, :]
    valid = np.ones(2 * nq, dtype=bool)
    k = result["K"]
    def predict(method):
        f = directory / f"{method}.npz"
        return memberships(f, eligible, valid, k, hashes[f.relative_to(root).as_posix()])
    truth = predict("reference")
    scores = {}
    err = 0.0
    for method, expected in result["means"].items():
        p = predict(method)
        sc = (p * truth).sum(1).reshape(nq, 2) / k
        with np.load(directory / f"{method}.npz") as f:
            err = max(err, compare(sc, f["expected_query_scores"]), compare(sc.mean(), expected))
        scores[method] = sc
    labs = np.unique(blocks)
    counts = np.array([(blocks == b).sum() for b in labs])
    draws = np.random.default_rng(2026).choice(len(labs), size=(2000, len(labs)), replace=True)
    for label, contrast in result["comparisons"].items():
        a, b = label.split(" - ")
        d = (scores[a] - scores[b]).mean(1)
        sums = np.array([d[blocks == block].sum() for block in labs])
        bt = sums[draws].sum(1) / counts[draws].sum(1)
        err = max(err, compare(d.mean(), contrast["diff"]),
                  compare(np.quantile(bt, [.025, .975]), contrast["conditional_ci95"]))
    return {"status": "PASS", "methods": len(scores), "query_direction_scores": len(scores) * nq * 2,
            "contrasts": len(result["comparisons"]), "max_abs_difference": err}


def rvalues(root, hashes):
    directory = root / "rvalues_comparison"
    data = root / "native_preparation/native_rvalues/data"
    expected = json.loads((directory / "SUMMARY.json").read_text())
    outputs = {}
    for task, result in expected["tasks"].items():
        with np.load(directory / f"{task}_scores.npz") as s, \
             np.load(data / "inputs" / f"{task}.npz") as inp, \
             np.load(data / "evaluation" / f"{task}.npz") as ev, \
             np.load(data / "membership" / f"{task}.npz") as original:
            own = inp["own_mask"]
            nq = len(own)
            k = int(inp["K"])
            valid = s["native_direction_valid"]
            nr = len(valid)
            fit = directory / f"{task}_fit.npz"
            pred = memberships(fit, ~np.tile(own, (2, 1)), valid, k, hashes[fit.relative_to(root).as_posix()])
            ref = ev["reference_membership"][None]
            new = (pred * ref).sum(2).reshape(nr, 2, nq).mean(1) / k
            conjugate = (original["membership"] * ref).sum(2).reshape(nr, 2, nq).mean(1) / k
            scores = np.concatenate([ev["baseline_query_scores"], conjugate[:, None], new[:, None]], axis=1)
            err = compare(scores, s["scores"])
            keep = valid.reshape(nr, 2, nq).all(axis=(0, 1))
            np.testing.assert_array_equal(keep, s["complete_query_mask"])
            mq = scores.mean(0)
            w = ev["bootstrap_weights"][:, keep]
            w /= w.sum(1)[:, None]
            bt = mq[:, keep] @ w.T
            means = mq[:, keep].mean(1)
            err = max(err, compare(bt, s["bootstrap"]))
            names = list(s["method_names"])
            for method, value in zip(names, means, strict=True):
                err = max(err, compare(value, result["means"][method]))
            for label, contrast in result["comparisons"].items():
                a, b = (names.index(v) for v in label.split(" - "))
                err = max(err, compare(means[a] - means[b], contrast["difference_P_at_K"]),
                          compare(np.quantile(bt[a] - bt[b], [.025, .975]), contrast["conditional_ci95"]))
            for m, v in zip(names[:-1], mq[:-1].mean(1), strict=True):
                err = max(err, compare(v, result["full_original_task_baselines"][m]))
            outputs[task] = {"status": "PASS", "complete_queries": int(keep.sum()), "original_queries": nq,
                             "native_successful_directions": int(valid.sum()),
                             "native_failed_directions": int(valid.size - valid.sum()), "max_abs_difference": err}
    return outputs


def replay(root, out):
    hashes = json.loads((root / "membership_hashes.json").read_text())
    result = {"mode": "Native output scoring from original scores at or above each eligible shortlist cutoff",
              "status": "PASS", "mixscale": mixscale(root, hashes), "rvalues": rvalues(root, hashes),
              "full_score_membership_hashes_matched": len(hashes)}
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result
