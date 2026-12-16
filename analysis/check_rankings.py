"""Rerank the held-out donor and compare the external RNA four-arm results to the paper sources."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def precision(scores, excluded, reference, k):
    """Expected hit fraction, distributing the last positions equally over ties."""
    scores = np.where(excluded, -np.inf, scores)
    cutoff = np.partition(scores, -k, axis=-1)[..., -k, None]
    if not np.all(np.isfinite(cutoff)):
        raise ValueError("Too few eligible candidates for this shortlist.")
    above, tied = scores > cutoff, scores == cutoff
    fraction = (k - above.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True)
    members = above + tied * fraction
    np.testing.assert_allclose(members.sum(axis=-1), k, atol=1e-10, rtol=0)
    return (members * reference).sum(axis=-1) / k


def check_external(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("External RNA comparisons have different arms or contrasts.")
        for k in expected:
            check_external(actual[k], expected[k])
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    data = args.root / "Data_S1/source_data"
    native = data / "v35/native_baselines/native_preparation/native_rvalues/data"
    by_state = {}
    with np.load(data / "mechanism/inputs/symbols_and_weights.npz") as weights:
        for state, cohort in (("rest", "D4_Rest"), ("stim", "D4_Stim8hr")):
            with np.load(native / "inputs" / (cohort + ".npz")) as panel:
                effects = panel["effect"]
                own = panel["own_mask"]
            with np.load(native / "evaluation" / (cohort + ".npz")) as reference:
                truth = reference["reference_membership"].reshape(2, *own.shape)
            results = {}
            for label, w in (("raw", 1.0), ("euclidean", weights[state + "_wE"][:, None, :]),
                             ("pertrank", weights[state + "_wG"][:, None, :])):
                ranked = effects * w
                inc = precision(ranked, own, truth[0], 25)
                dec = precision(-ranked, own, truth[1], 25)
                results[label] = float((inc.mean() + dec.mean()) / 2)
            by_state[cohort] = results
    mean = {k: sum(x[k] for x in by_state.values()) / len(by_state) for k in next(iter(by_state.values()))}
    with (data / "figures/benchmark_scores.csv").open() as f:
        paper = {x["arm"]: float(x["point"]) for x in csv.DictReader(f) if x["group"] == "g002"}
    for name, value in mean.items():
        np.testing.assert_allclose(value, paper[name], atol=1e-12, rtol=0)

    actual = json.loads(args.external.read_text())
    expected = json.loads((data / "new_results/four_arm_summary.json").read_text())
    for donor, rows in expected["sources"].items():
        for field in ("means", "contrasts", "nomination_accounting"):
            check_external(actual["sources"][donor][field], rows[field])
    check_external(actual["equal_source_descriptive_mean"], expected["equal_source_descriptive_mean"])
    report = {"P_at_25": by_state, "equal_state_P_at_25": mean,
              "external_RNA": "Three source-donor rankings, four arms, paired intervals and replacement accounting matched."}
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
