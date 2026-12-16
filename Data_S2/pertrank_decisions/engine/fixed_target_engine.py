#!/usr/bin/env python3
"""Fixed-target PertRank four-arm engine.

The fitted metric M, reliability formula, beta grid, BA acquisition and CF
parameters are inherited unchanged from the submission. Corrections are exact
integer budgets and a common expected-boundary-tie scorer. No fitting function
accepts a held-out reference. A historical reference-selected panel may be used
for software regression, but never relabelled as fixed-target confirmation.

Array convention throughout this file: candidate, cell, query. Query eligibility
is candidate x query and applies to calibration, acquisition and evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm

BETA_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9)
ARM_NAMES = (
    "Unif_Unw", "Unif_Eucl", "Unif_PR_samepilot",
    "BA_EuclA_EuclS", "BA_GeomA_EuclS", "BA_EuclA_GeomS", "BA_GeomA_GeomS",
    "CF_EuclA_EuclS", "CF_GeomA_EuclS", "CF_EuclA_GeomS", "CF_GeomA_GeomS",
)


def array_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reconstruct_gram_matrices(gram_diag: np.ndarray, gram_offdiag: np.ndarray) -> np.ndarray:
    n, m = gram_diag.shape
    iu = np.triu_indices(m, k=1)
    if gram_offdiag.shape != (n, len(iu[0])):
        raise ValueError("Invalid compressed Gram shape")
    gram = np.zeros((n, m, m), dtype=np.float64)
    gram[:, iu[0], iu[1]] = gram_offdiag
    gram[:, iu[1], iu[0]] = gram_offdiag
    ii = np.arange(m)
    gram[:, ii, ii] = gram_diag
    return gram


@dataclass(frozen=True)
class OnlinePanel:
    """Only online inputs. Deliberately contains no held-out reference field.

    readouts must already be centered by the matching online control mean.
    ctrl_variance is measured at the same readout level as readouts. For a
    program it must come from per-cell program scores or q.T @ Sigma @ q;
    sum/mean of marginal gene variances is not accepted as a program variance.
    """
    dataset: str
    target_type: str
    gram: np.ndarray
    projections: np.ndarray
    readouts: np.ndarray
    ctrl_variance: np.ndarray
    trC: float
    lamC: np.ndarray
    n_ctrl_online: int
    G: int
    candidate_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    eligibility: np.ndarray
    covariance_method: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, K: int) -> None:
        n, cells, q = self.readouts.shape
        if self.gram.shape != (n, cells, cells):
            raise ValueError("Full-profile Gram and readout cell axes differ")
        if self.projections.shape[:2] != (n, cells):
            raise ValueError("Projection axes differ")
        if self.projections.shape[2] != len(self.lamC):
            raise ValueError("Projection dimension differs from control spectrum")
        if len(self.candidate_ids) != n or len(set(self.candidate_ids)) != n:
            raise ValueError("Candidate IDs must be unique and match arrays")
        if len(self.query_ids) != q or len(set(self.query_ids)) != q:
            raise ValueError("Query IDs must be unique and match arrays")
        if self.eligibility.shape != (n, q):
            raise ValueError("Eligibility must be candidate x query")
        if np.min(self.eligibility.sum(axis=0)) <= K:
            raise ValueError("Each query needs more than K eligible candidates for acquisition")
        if self.ctrl_variance.shape != (q,) or np.any(self.ctrl_variance <= 0):
            raise ValueError("Positive measured variance required for every readout")
        if self.n_ctrl_online < 2 or self.G < 1:
            raise ValueError("Invalid control count or geometry gene count")
        if self.target_type == "programs" and self.covariance_method not in {
            "direct_per_cell_program_scores", "full_control_covariance"
        }:
            raise ValueError("Programs require real control covariance or directly measured score variance")
        for name in ("gram", "projections", "readouts", "ctrl_variance", "lamC"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"Nonfinite {name}")
        if not np.allclose(self.gram, np.swapaxes(self.gram, 1, 2), atol=1e-10):
            raise ValueError("Gram matrices must be symmetric")

    @property
    def scope(self) -> str:
        return str(self.metadata.get("scope", "unverified_target_provenance"))


@dataclass(frozen=True)
class HeldoutReference:
    """Read-only evaluation object, never supplied to fitting functions."""
    readouts: np.ndarray
    candidate_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    B_bar: int = 30
    B1: int | None = None
    K: int = 25
    n_repeats: int = 32
    seed: int = 2026
    beta_grid: tuple[float, ...] = BETA_GRID
    # These are the original fixed acquisition/allocation parameters.
    alpha: float = 0.50
    eta_cf: float = 0.45
    min_add_cf: int = 8

    @property
    def pilot_depth(self) -> int:
        return self.B1 if self.B1 is not None else (8 if self.B_bar == 20 else 10)


@dataclass
class Moments:
    m2: np.ndarray
    vbar: np.ndarray
    projection_mean: np.ndarray
    projection_variance: np.ndarray
    readout_mean: np.ndarray
    readout_variance: np.ndarray
    counts: np.ndarray


def stats_from_subsets(panel: OnlinePanel, subsets: Sequence[np.ndarray]) -> Moments:
    n, _, q = panel.readouts.shape
    k = panel.projections.shape[2]
    m2, vbar = np.empty(n), np.empty(n)
    pm, pv = np.empty((n, k)), np.empty((n, k))
    ym, yv = np.empty((n, q)), np.empty((n, q))
    counts = np.empty(n, dtype=np.int64)
    for j, sub in enumerate(subsets):
        b = len(sub)
        if b < 2:
            raise ValueError("At least two cells are required per variance estimate")
        counts[j] = b
        gram = panel.gram[j][np.ix_(sub, sub)]
        total = float(gram.sum())
        m2[j] = total / (b * b * panel.G)
        vbar[j] = (float(np.trace(gram)) - total / b) / ((b - 1) * panel.G)
        p, y = panel.projections[j, sub], panel.readouts[j, sub]
        pm[j], pv[j] = p.mean(axis=0), p.var(axis=0, ddof=1)
        ym[j], yv[j] = y.mean(axis=0), y.var(axis=0, ddof=1)
    return Moments(m2, vbar, pm, pv, ym, yv, counts)


def compute_pertrank_weights(stats: Moments, panel: OnlinePanel, beta: float) -> np.ndarray:
    """Submission formula, unchanged. M(beta)=I-beta*U*U.T."""
    proj_e = np.sum(stats.projection_mean ** 2, axis=1) / panel.G
    proj_v = np.sum(stats.projection_variance, axis=1) / panel.G
    nu_0 = stats.vbar / stats.counts + panel.trC / (panel.G * panel.n_ctrl_online)
    a_M = stats.m2 - beta * proj_e
    nu_M = nu_0 - beta * (
        proj_v / stats.counts + float(np.sum(panel.lamC)) / (panel.G * panel.n_ctrl_online)
    )
    return np.where(a_M > 0, np.clip(1 - nu_M / np.maximum(a_M, 1e-15), 0, 1), 0)


def coordinate_plugin_weights(stats: Moments, panel: OnlinePanel) -> np.ndarray:
    """Coordinate plug-in variance shrinkage. Not native ASH, EB or James-Stein."""
    se2 = np.maximum(
        stats.readout_variance / stats.counts[:, None]
        + panel.ctrl_variance[None, :] / panel.n_ctrl_online, 1e-10
    )
    y2 = stats.readout_mean ** 2
    return np.where(y2 > 0, np.clip(1 - se2 / np.maximum(y2, 1e-12), 0, 1), 0)


def top_k_membership(scores: np.ndarray, K: int, eligible: np.ndarray | None = None) -> np.ndarray:
    """Expected membership under uniform resolution of exact boundary ties.

    This same function is used for pilot calibration, predictions and reference
    rankings. Numerical near-ties are not collapsed into artificial exact ties.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("Expected a score vector")
    mask = np.ones(scores.size, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if mask.shape != scores.shape or K <= 0 or int(mask.sum()) < K:
        raise ValueError("Invalid eligibility or K")
    if not np.isfinite(scores[mask]).all():
        raise ValueError("Nonfinite eligible scores")
    threshold = np.partition(scores[mask], -K)[-K]
    above = mask & (scores > threshold)
    at = mask & (scores == threshold)
    membership = above.astype(np.float64)
    membership[at] = (K - int(above.sum())) / int(at.sum())
    if not np.isclose(membership.sum(), K, atol=1e-10):
        raise AssertionError("Membership does not sum to K")
    return membership


def bidirectional_memberships(scores: np.ndarray, K: int, eligibility: np.ndarray) -> np.ndarray:
    """candidate x query -> query x direction(up,down) x candidate."""
    n, q = scores.shape
    out = np.empty((q, 2, n), dtype=np.float64)
    for i in range(q):
        out[i, 0] = top_k_membership(scores[:, i], K, eligibility[:, i])
        out[i, 1] = top_k_membership(-scores[:, i], K, eligibility[:, i])
    return out


def expected_bidirectional_p_at_k(
    scores: np.ndarray, reference_scores: np.ndarray, K: int, eligibility: np.ndarray
) -> float:
    pred = bidirectional_memberships(scores, K, eligibility)
    ref = bidirectional_memberships(reference_scores, K, eligibility)
    return float(np.mean(np.sum(pred * ref, axis=2) / K))


def calibrate_pilot_beta(
    panel: OnlinePanel, pilot_subsets: Sequence[np.ndarray], config: RunConfig
) -> tuple[float, dict[str, float]]:
    """Two-way pilot split-half agreement; no held-out reference is available."""
    a = stats_from_subsets(panel, [s[: len(s) // 2] for s in pilot_subsets])
    b = stats_from_subsets(panel, [s[len(s) // 2 :] for s in pilot_subsets])
    k_eff = min(config.K, max(1, int(panel.eligibility.sum(axis=0).min()) // 3))
    ref_a = bidirectional_memberships(a.readout_mean, k_eff, panel.eligibility)
    ref_b = bidirectional_memberships(b.readout_mean, k_eff, panel.eligibility)
    best_beta, best_score = float(min(config.beta_grid)), -np.inf
    cv = {}
    for beta in sorted(config.beta_grid):
        wa = compute_pertrank_weights(a, panel, beta)
        wb = compute_pertrank_weights(b, panel, beta)
        ma = bidirectional_memberships(a.readout_mean * wa[:, None], k_eff, panel.eligibility)
        mb = bidirectional_memberships(b.readout_mean * wb[:, None], k_eff, panel.eligibility)
        score = float(0.5 * np.mean(np.sum(ma * ref_b + mb * ref_a, axis=2) / k_eff))
        cv[str(float(beta))] = score
        if score > best_score + 1e-12:
            best_beta, best_score = float(beta), score
    return best_beta, cv


def compute_boundary_acquisition(
    stats: Moments, weights: np.ndarray, panel: OnlinePanel, B2_ref: int,
    K: int, alpha: float = 0.5
) -> np.ndarray:
    """Original BA acquisition; eligibility is the fixed biological exclusion."""
    y, qvar = stats.readout_mean, stats.readout_variance
    n, q = y.shape
    wm = weights[:, None] if weights.ndim == 1 else weights
    wscalar = weights if weights.ndim == 1 else weights.mean(axis=1)
    b = stats.counts[:, None]
    s = wm * y
    se1 = np.sqrt(np.maximum(qvar / b + panel.ctrl_variance[None, :] / panel.n_ctrl_online, 1e-10))
    se2 = np.sqrt(np.maximum(qvar / (b + B2_ref) + panel.ctrl_variance[None, :] / panel.n_ctrl_online, 1e-10))
    delta_se = np.maximum(se1 - se2, 0)
    tau = np.maximum(wm * se1, 0.08 * se1)
    util = np.zeros(n)
    for i in range(q):
        mask = panel.eligibility[:, i]
        sq, tq, dq = s[:, i], tau[:, i], delta_se[:, i]
        ordered = np.sort(sq[mask])
        k_eff = min(K, max(1, len(ordered) - 2))
        c_up = 0.5 * (ordered[-k_eff] + ordered[-k_eff - 1])
        c_dn = 0.5 * (ordered[k_eff - 1] + ordered[k_eff])
        z_up, z_dn = (sq - c_up) / tq, (c_dn - sq) / tq
        u_up = (norm.cdf(-np.abs(z_up)) + alpha * norm.cdf(z_up)) * dq
        u_dn = (norm.cdf(-np.abs(z_dn)) + alpha * norm.cdf(z_dn)) * dq
        util += np.where(mask, np.maximum(u_up, u_dn), 0)
    return util / (float(util.mean()) + 1e-12) * (0.25 + 0.75 * wscalar)


def _utility_order(utility: np.ndarray, candidate_ids: Sequence[str]) -> np.ndarray:
    """Deterministic ID tie rule for resource allocation, not P@K scoring."""
    return np.lexsort((np.asarray(candidate_ids, dtype=str), -np.asarray(utility)))


def balanced_active_allocation(
    utility: np.ndarray, total_stage2_cells: int, active_count: int,
    max_add_per_target: int, candidate_ids: Sequence[str]
) -> np.ndarray:
    """Original BA selected set, exact-budget equal allocation plus remainder."""
    n = len(utility)
    if not 1 <= active_count <= n or total_stage2_cells < 0:
        raise ValueError("Invalid active count or budget")
    if total_stage2_cells > active_count * max_add_per_target:
        raise ValueError("BA budget exceeds capacity of the prespecified active set")
    chosen = _utility_order(utility, candidate_ids)[:active_count]
    base, remainder = divmod(int(total_stage2_cells), active_count)
    out = np.zeros(n, dtype=np.int64)
    out[chosen] = base
    out[chosen[:remainder]] += 1
    if out.sum() != total_stage2_cells or out.max() > max_add_per_target:
        raise AssertionError("BA budget/cap failure")
    return out


def capped_fractional_allocation(
    utility: np.ndarray, total_stage2_cells: int, max_add_per_target: int,
    candidate_ids: Sequence[str], eta_active: float = 0.45, min_add: int = 8
) -> np.ndarray:
    """Original CF active set, .75 exponent and floor, exact feasible budget.

    The original implementation stopped after ten passes or one residual pass.
    This version continues the same allocation rule until all cells are assigned.
    It does not silently expand the active set when capacity is insufficient.
    """
    n = len(utility)
    active_count = max(1, int(round(eta_active * n)))
    if total_stage2_cells < 0 or max_add_per_target < 0:
        raise ValueError("Negative budget/cap")
    if total_stage2_cells > active_count * max_add_per_target:
        raise ValueError("CF budget exceeds capacity of the prespecified active set")
    selected = _utility_order(utility, candidate_ids)[:active_count]
    out = np.zeros(n, dtype=np.int64)
    if total_stage2_cells == 0:
        return out
    base = min(min_add, total_stage2_cells // active_count, max_add_per_target)
    alloc = np.full(active_count, base, dtype=np.int64)
    remaining = int(total_stage2_cells - alloc.sum())
    weights = np.maximum(utility[selected], 1e-9) ** 0.75
    while remaining > 0:
        room = max_add_per_target - alloc
        active = room > 0
        if not active.any():
            raise AssertionError("Feasible CF allocation exhausted capacity")
        adds = np.minimum(
            np.floor(remaining * weights[active] / weights[active].sum()).astype(np.int64),
            room[active],
        )
        alloc[active] += adds
        allocated = int(adds.sum())
        remaining -= allocated
        if allocated == 0:
            # selected is already ordered by utility and stable candidate ID.
            for i in np.flatnonzero(alloc < max_add_per_target):
                if remaining == 0:
                    break
                alloc[i] += 1
                remaining -= 1
    out[selected] = alloc
    if out.sum() != total_stage2_cells or out.max() > max_add_per_target:
        raise AssertionError("CF budget/cap failure")
    return out


def transform_readouts_with_covariance(
    readouts: np.ndarray, query_weights: np.ndarray, ctrl_covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Linear programs with full control covariance; no diagonal shortcut.

    readouts: candidate x cell x source_gene; weights: source_gene x program.
    Covariance can be computed directly from matching control cells. If source
    genes are unavailable this function cannot manufacture missing program data.
    """
    g = readouts.shape[2]
    if query_weights.shape[0] != g or ctrl_covariance.shape != (g, g):
        raise ValueError("A full aligned control covariance matrix is required")
    if not np.allclose(ctrl_covariance, ctrl_covariance.T, atol=1e-10):
        raise ValueError("Control covariance must be symmetric")
    variances = np.einsum("gp,gh,hp->p", query_weights, ctrl_covariance, query_weights)
    if np.any(variances <= 0):
        raise ValueError("Program variances must be positive")
    return readouts @ query_weights, variances


@dataclass
class FrozenPredictions:
    records: list[dict[str, Any]]
    scores: np.ndarray  # record x candidate x query
    weights: np.ndarray  # record x candidate
    allocations: np.ndarray  # additional cells: record x candidate
    eligibility: np.ndarray
    ctrl_sd: np.ndarray
    candidate_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    config: dict[str, Any]
    provenance: dict[str, Any]
    calibration: list[dict[str, Any]]
    pilot_diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "frozen_predictions.npz", scores=self.scores, weights=self.weights,
            allocations=self.allocations, eligibility=self.eligibility, ctrl_sd=self.ctrl_sd,
            candidate_ids=np.asarray(self.candidate_ids), query_ids=np.asarray(self.query_ids),
        )
        write_csv(directory / "prediction_manifest.csv", self.records)
        write_json(directory / "calibration.json", self.calibration)
        if self.pilot_diagnostics:
            np.savez_compressed(directory / "pilot_diagnostics.npz", **self.pilot_diagnostics)
        write_json(directory / "prediction_metadata.json", {
            "config": self.config, "provenance": self.provenance,
            "records": self.records,
            "frozen_arrays_sha256": array_hash(self.scores, self.weights, self.allocations),
        })

    @classmethod
    def load(cls, directory: Path) -> "FrozenPredictions":
        meta = json.loads((directory / "prediction_metadata.json").read_text())
        with np.load(directory / "frozen_predictions.npz", allow_pickle=False) as d:
            bundle = cls(
                meta["records"], d["scores"], d["weights"], d["allocations"],
                d["eligibility"], d["ctrl_sd"], tuple(d["candidate_ids"].tolist()),
                tuple(d["query_ids"].tolist()), meta["config"], meta["provenance"],
                json.loads((directory / "calibration.json").read_text()),
            )
        if array_hash(bundle.scores, bundle.weights, bundle.allocations) != meta["frozen_arrays_sha256"]:
            raise ValueError("Frozen prediction checksum mismatch")
        if (directory / "pilot_diagnostics.npz").exists():
            with np.load(directory / "pilot_diagnostics.npz", allow_pickle=False) as d:
                bundle.pilot_diagnostics = {key: d[key] for key in d.files}
        return bundle


def fit_single_panel(panel: OnlinePanel, config: RunConfig, output_dir: Path | None = None) -> FrozenPredictions:
    """Fit all frozen online predictions. This API cannot see evaluation labels."""
    panel.validate(config.K)
    n, pool, q = panel.readouts.shape
    b1 = config.pilot_depth
    if b1 < 4 or b1 > config.B_bar or config.B_bar > pool or config.n_repeats < 1:
        raise ValueError("Invalid pilot, total depth or repeats")
    total_s2 = int((config.B_bar - b1) * n)
    eta_ba = 0.35 if config.B_bar <= 25 else 0.40
    active_ba = max(int(round(eta_ba * n)), config.K + 5)
    b2_ref = min(int(round(total_s2 / active_ba)), pool - b1)
    records, all_scores, all_weights, all_allocations, calibration = [], [], [], [], []
    diagnostics: dict[str, list[np.ndarray]] = {key: [] for key in (
        "readout_mean", "readout_variance", "m2", "vbar", "weight_E", "weight_G", "utility_E", "utility_G",
        "permutations", "projection_mean", "projection_variance",
    )}
    for repeat in range(config.n_repeats):
        seed = config.seed + 50000 + 100 * config.B_bar + repeat
        rng = np.random.default_rng(seed)
        perms = np.asarray([rng.permutation(pool) for _ in range(n)])
        pilot = [p[:b1] for p in perms]
        sample_hash = array_hash(perms)
        beta, cv_scores = calibrate_pilot_beta(panel, pilot, config)
        pilot_stats = stats_from_subsets(panel, pilot)
        w1e = compute_pertrank_weights(pilot_stats, panel, 0.0)
        w1g = compute_pertrank_weights(pilot_stats, panel, beta)
        ue = compute_boundary_acquisition(pilot_stats, w1e, panel, b2_ref, config.K, config.alpha)
        ug = compute_boundary_acquisition(pilot_stats, w1g, panel, b2_ref, config.K, config.alpha)
        for key, value in {
            "readout_mean": pilot_stats.readout_mean, "readout_variance": pilot_stats.readout_variance,
            "m2": pilot_stats.m2, "vbar": pilot_stats.vbar, "weight_E": w1e, "weight_G": w1g,
            "utility_E": ue, "utility_G": ug, "permutations": perms,
            "projection_mean": pilot_stats.projection_mean,
            "projection_variance": pilot_stats.projection_variance,
        }.items():
            diagnostics[key].append(value.copy())
        allocation_map = {
            "Unif": np.full(n, config.B_bar - b1, dtype=np.int64),
            "BA_E": balanced_active_allocation(ue, total_s2, active_ba, pool - b1, panel.candidate_ids),
            "BA_G": balanced_active_allocation(ug, total_s2, active_ba, pool - b1, panel.candidate_ids),
            "CF_E": capped_fractional_allocation(ue, total_s2, pool - b1, panel.candidate_ids, config.eta_cf, config.min_add_cf),
            "CF_G": capped_fractional_allocation(ug, total_s2, pool - b1, panel.candidate_ids, config.eta_cf, config.min_add_cf),
        }
        final_map = {}
        for alloc_name, allocations in allocation_map.items():
            subsets = [perms[j, :b1 + int(allocations[j])] for j in range(n)]
            stats = stats_from_subsets(panel, subsets)
            final_map[alloc_name] = (
                stats, compute_pertrank_weights(stats, panel, 0.0),
                compute_pertrank_weights(stats, panel, beta),
            )
        calibration.append({
            "repeat": repeat, "seed": seed, "beta": beta, "pilot_hash": array_hash(perms[:, :b1]),
            "sample_hash": sample_hash, "cv_scores": cv_scores,
            "zero_weight_eucl": int(np.sum(w1e == 0)), "zero_weight_geom": int(np.sum(w1g == 0)),
            "utility_corr": float(np.corrcoef(ue, ug)[0, 1]) if np.std(ue) * np.std(ug) > 0 else None,
        })
        for method in ARM_NAMES:
            if method.startswith("Unif"):
                allocation_key = "Unif"
                score_kind = "U" if method == "Unif_Unw" else ("E" if method == "Unif_Eucl" else "G")
                beta_alloc: float | str = ""
            else:
                regime, alloc_kind, score_label = method.split("_")
                allocation_key = f"{regime}_{'E' if alloc_kind == 'EuclA' else 'G'}"
                score_kind = "E" if score_label == "EuclS" else "G"
                beta_alloc = 0.0 if alloc_kind == "EuclA" else beta
            stats, we, wg = final_map[allocation_key]
            weights = np.ones(n) if score_kind == "U" else (we if score_kind == "E" else wg)
            scores = stats.readout_mean * weights[:, None]
            allocation = allocation_map[allocation_key]
            if int(stats.counts.sum()) != config.B_bar * n:
                raise AssertionError("Total cell budget not conserved")
            records.append({
                "dataset": panel.dataset,
                "regime": "uniform" if method.startswith("Unif") else "two_stage",
                "target_type": panel.target_type, "scope": panel.scope,
                "B_bar": config.B_bar, "B1": b1, "repeat": repeat, "method": method,
                "beta_alloc": beta_alloc, "beta_score": "" if score_kind == "U" else (0.0 if score_kind == "E" else beta),
                "K": config.K, "realized_B": float(stats.counts.mean()),
                "total_cells": int(stats.counts.sum()), "total_stage2_cells": int(allocation.sum()),
                "allocation_hash": array_hash(allocation), "sample_hash": sample_hash,
                "prediction_hash": array_hash(scores),
            })
            all_scores.append(scores.copy())
            all_weights.append(weights.copy())
            all_allocations.append(allocation.copy())
    provenance = dict(panel.metadata)
    provenance.update({
        "fitting_uses_reference": False, "covariance_method": panel.covariance_method,
        "uniform_beta_source": "same stage-1 pilot as adaptive arms",
        "metric_formula": "M=I-beta U U^T; unchanged submission reliability formula",
        "online_input_sha256": array_hash(
            panel.gram, panel.projections, panel.readouts, panel.ctrl_variance, panel.eligibility,
            panel.lamC, np.asarray([panel.trC, panel.n_ctrl_online, panel.G]),
            np.asarray(panel.candidate_ids), np.asarray(panel.query_ids),
        ),
        "tie_policy": "uniform expected membership at exact boundary ties, for both prediction and reference",
        "integer_budget_policy": "exact total; stable utility/candidate-ID remainder; fixed active-set capacity",
    })
    bundle = FrozenPredictions(
        records, np.stack(all_scores), np.stack(all_weights), np.stack(all_allocations),
        panel.eligibility.copy(), np.sqrt(panel.ctrl_variance), panel.candidate_ids,
        panel.query_ids, asdict(config), provenance, calibration,
        {key: np.stack(value) for key, value in diagnostics.items()},
    )
    for a in (bundle.scores, bundle.weights, bundle.allocations, bundle.eligibility, bundle.ctrl_sd):
        a.setflags(write=False)
    if output_dir is not None:
        bundle.save(output_dir)
    return bundle


def score_frozen_predictions(
    bundle: FrozenPredictions, reference: HeldoutReference, output_dir: Path | None = None
) -> dict[str, Any]:
    """Only this evaluation stage receives held-out effects; no refitting occurs."""
    if reference.candidate_ids != bundle.candidate_ids or reference.query_ids != bundle.query_ids:
        raise ValueError("Reference IDs/order do not match frozen predictions")
    n, q = bundle.scores.shape[1:]
    if reference.readouts.shape != (n, q) or not np.isfinite(reference.readouts).all():
        raise ValueError("Invalid held-out reference effects")
    K = int(bundle.config["K"])
    ref_membership = bidirectional_memberships(reference.readouts, K, bundle.eligibility)
    signed_ref = np.stack((reference.readouts.T, -reference.readouts.T), axis=1) / bundle.ctrl_sd[:, None, None]
    aggregate_rows, query_rows, member_rows = [], [], []
    all_membership = np.empty((len(bundle.records), q, 2, n), dtype=np.float64)
    for i, (record, scores) in enumerate(zip(bundle.records, bundle.scores)):
        members = bidirectional_memberships(scores, K, bundle.eligibility)
        all_membership[i] = members
        precision = np.sum(members * ref_membership, axis=2) / K
        utility = np.sum(members * signed_ref, axis=2) / K
        row = dict(record)
        row.update({"p_at_k": float(precision.mean()), "p_at_25": float(precision.mean()) if K == 25 else "",
                    "response_utility": float(utility.mean())})
        aggregate_rows.append(row)
        for qi, query in enumerate(bundle.query_ids):
            for di, direction in enumerate(("up", "down")):
                qr = dict(record)
                qr.update({"query": query, "direction": direction, "p_at_k": float(precision[qi, di]),
                           "response_utility": float(utility[qi, di])})
                query_rows.append(qr)
    contrasts = []
    by_key = {(r["repeat"], r["method"]): i for i, r in enumerate(bundle.records)}
    for repeat in sorted(set(r["repeat"] for r in bundle.records)):
        for regime in ("BA", "CF"):
            ee, ge, eg, gg = [f"{regime}_{a}A_{s}S" for a, s in (
                ("Eucl", "Eucl"), ("Geom", "Eucl"), ("Eucl", "Geom"), ("Geom", "Geom")
            )]
            pairs = [("allocation_at_E", ge, ee), ("score_at_E", eg, ee),
                     ("allocation_at_G", gg, eg), ("score_at_G", gg, ge),
                     ("total_geometry", gg, ee), ("adaptive_vs_uniform_G", gg, "Unif_PR_samepilot")]
            for label, test, base in pairs:
                ti, bi = by_key[(repeat, test)], by_key[(repeat, base)]
                delta_members = all_membership[ti] - all_membership[bi]
                swaps = np.maximum(delta_members, 0).sum(axis=2)
                in_sum = np.sum(np.maximum(delta_members, 0) * signed_ref, axis=2)
                out_sum = np.sum(np.maximum(-delta_members, 0) * signed_ref, axis=2)
                for qi, query in enumerate(bundle.query_ids):
                    for di, direction in enumerate(("up", "down")):
                        m = float(swaps[qi, di])
                        contrasts.append({
                            "dataset": bundle.records[ti]["dataset"], "target_type": bundle.records[ti]["target_type"],
                            "scope": bundle.records[ti]["scope"], "B_bar": bundle.config["B_bar"],
                            "B1": bundle.records[ti]["B1"], "repeat": repeat, "regime": regime,
                            "contrast": label, "test": test, "base": base,
                            "query": query, "direction": direction, "K": K,
                            "delta_p_at_k": float(np.sum(delta_members[qi, di] * ref_membership[qi, di]) / K),
                            "delta_response_utility": float((in_sum[qi, di] - out_sum[qi, di]) / K),
                            "swapped_members": m,
                            "incoming_reference_mean": float(in_sum[qi, di] / m) if m else "",
                            "outgoing_reference_mean": float(out_sum[qi, di] / m) if m else "",
                        })
    summary = summarize_results(aggregate_rows)
    output = {"results": aggregate_rows, "query_results": query_rows, "contrasts": contrasts,
              "summary": summary, "reference_sha256": array_hash(reference.readouts)}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "results.csv", aggregate_rows)
        write_csv(output_dir / "query_results.csv", query_rows)
        write_csv(output_dir / "contrasts_by_query.csv", contrasts)
        write_json(output_dir / "summary.json", summary)
        write_json(output_dir / "reference_audit.json", {
            "reference_sha256": array_hash(reference.readouts), "reference_metadata": reference.metadata,
            "prediction_sha256": array_hash(bundle.scores, bundle.weights, bundle.allocations),
            "reference_access_stage": "scoring of frozen online predictions only",
        })
        np.savez_compressed(output_dir / "candidate_records.npz", allocations=bundle.allocations,
                            weights=bundle.weights, memberships=all_membership, reference_memberships=ref_membership,
                            candidate_ids=np.asarray(bundle.candidate_ids), query_ids=np.asarray(bundle.query_ids))
    return output


def summarize_results(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    methods = sorted(set(r["method"] for r in rows))
    lookup = {(int(r["repeat"]), r["method"]): r for r in rows}
    repeats = sorted(set(int(r["repeat"]) for r in rows))
    summary: dict[str, Any] = {"condition": {k: rows[0][k] for k in ("dataset", "target_type", "scope", "B_bar", "B1", "K")},
                               "n_repeats": len(repeats), "methods": {}, "paired_contrasts": {},
                               "uncertainty_scope": "conditional on candidate pool, fixed targets, controls, reference, and cell reservoir; resampling repeats are not biological replicates"}
    def moment(values: Sequence[float]) -> dict[str, Any]:
        a = np.asarray(values, dtype=float)
        se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None
        return {"mean": float(a.mean()), "se": se, "n_positive": int(np.sum(a > 0)), "values": a.tolist()}
    for method in methods:
        summary["methods"][method] = {
            metric: moment([float(lookup[(r, method)][metric]) for r in repeats])
            for metric in ("p_at_k", "response_utility")
        }
    for regime in ("BA", "CF"):
        ee, ge, eg, gg = [f"{regime}_{a}A_{s}S" for a, s in (
            ("Eucl", "Eucl"), ("Geom", "Eucl"), ("Eucl", "Geom"), ("Geom", "Geom")
        )]
        contrasts = {
            "allocation_at_E": {ge: 1, ee: -1}, "score_at_E": {eg: 1, ee: -1},
            "allocation_at_G": {gg: 1, eg: -1}, "score_at_G": {gg: 1, ge: -1},
            "total_geometry": {gg: 1, ee: -1}, "interaction": {gg: 1, ge: -1, eg: -1, ee: 1},
            "adaptive_vs_uniform_G": {gg: 1, "Unif_PR_samepilot": -1},
        }
        for name, terms in contrasts.items():
            summary["paired_contrasts"][f"{regime}_{name}"] = {
                metric: moment([sum(coef * float(lookup[(r, method)][metric]) for method, coef in terms.items()) for r in repeats])
                for metric in ("p_at_k", "response_utility")
            }
    return summary


def evaluate_single_panel(
    online: OnlinePanel, reference: HeldoutReference, config: RunConfig,
    output_dir: str | Path | None = None
) -> dict[str, Any]:
    """Convenience wrapper: online fit -> freeze/write -> read-only evaluation."""
    path = Path(output_dir) if output_dir is not None else None
    fitted = fit_single_panel(online, config, path)
    return score_frozen_predictions(fitted, reference, path)


def online_from_npz(path: str | Path, target_type: str = "genes", allow_legacy: bool = False) -> OnlinePanel:
    """Read only explicitly named online arrays, even if a legacy NPZ has ref_q.

    New inputs use original geometry field names plus fixed eff_q, ctrl_q_var,
    query_gene_names, eligibility, metadata_json and covariance_method. A new
    program input must declare directly measured score variance or full covariance.
    The preferred workflow stores held-out ref_q in a separate reference NPZ.
    """
    with np.load(path, allow_pickle=True) as d:
        metadata = json.loads(str(d["metadata_json"])) if "metadata_json" in d else {}
        if not metadata.get("scope"):
            if not allow_legacy:
                raise ValueError("Missing fixed-target provenance. Historical caches need --allow-legacy")
            metadata["scope"] = "legacy_reference_selected_regression"
            metadata["warning"] = "The historical query panel was selected using held-out reference effects; this is software regression only."
        if metadata["scope"] != "fixed_target_confirmation" and not allow_legacy:
            raise ValueError("Input is not designated as fixed-target confirmation")
        candidate_ids = tuple(str(x) for x in d["pert_names"])
        query_ids = tuple(str(x) for x in d["query_gene_names"])
        y = d["eff_q"].astype(np.float64)
        eligibility = d["eligibility"].astype(bool) if "eligibility" in d else np.ones((y.shape[0], y.shape[2]), dtype=bool)
        covariance_method = str(d["covariance_method"]) if "covariance_method" in d else "direct_gene_variance"
        panel = OnlinePanel(
            str(d["name"]), target_type, reconstruct_gram_matrices(d["gram_diag"], d["gram_offdiag"]),
            d["proj"].astype(np.float64), y, d["ctrl_q_var"].astype(np.float64),
            float(d["trC"]), d["lam_hat"].astype(np.float64), int(d["n_ctrl_onl"]), int(d["G"]),
            candidate_ids, query_ids, eligibility, covariance_method, metadata,
        )
    for value in (panel.gram, panel.projections, panel.readouts, panel.ctrl_variance, panel.lamC, panel.eligibility):
        value.setflags(write=False)
    return panel


def reference_from_npz(path: str | Path) -> HeldoutReference:
    with np.load(path, allow_pickle=True) as d:
        effect = d["ref_q"].astype(np.float64)
        candidate_ids = tuple(str(x) for x in d["pert_names"])
        query_ids = tuple(str(x) for x in d["query_gene_names"])
        metadata = json.loads(str(d["reference_metadata_json"])) if "reference_metadata_json" in d else {"source_file": str(path)}
    effect.setflags(write=False)
    return HeldoutReference(effect, candidate_ids, query_ids, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-type", choices=("genes", "programs"), default="genes")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-legacy", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    online = online_from_npz(args.online, args.target_type, args.allow_legacy)
    config = RunConfig(args.budget, args.pilot, args.k or (10 if args.target_type == "programs" else 25), args.repeats, args.seed)
    frozen = fit_single_panel(online, config, args.out)
    if args.fit_only:
        print(json.dumps({"status": "predictions_frozen", "records": len(frozen.records), "scope": online.scope}))
        return
    # The reference archive is first opened after fitting and writing predictions.
    if args.reference is None:
        raise ValueError("Pass --reference, or --fit-only; held-out data are never inferred")
    reference = reference_from_npz(args.reference)
    result = score_frozen_predictions(frozen, reference, args.out)
    print(json.dumps(result["summary"], default=_json_default))


if __name__ == "__main__":
    main()
