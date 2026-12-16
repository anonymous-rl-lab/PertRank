"""Composable PertRank estimators. Only evaluate() accepts held-out effects.

Online panels are normalized outside the model. Fit reads the selected cells;
no fitted object holds a panel, residual cell pool or external reference.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Callable
from numbers import Integral
import numpy as np

if __package__:
    from .engine import fixed_target_engine as engine
else:
    from engine import fixed_target_engine as engine

OnlinePanel = engine.OnlinePanel
HeldoutReference = engine.HeldoutReference


def _freeze(x):
    a = np.ascontiguousarray(x)
    if a.dtype.hasobject:
        raise ValueError("Expected a numerical array")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _integer(value, label, lower=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
        raise ValueError(f"{label} must be an integer >= {lower}")
    return int(value)


def _array(x, shape, name):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite and have shape {shape}")
    return a


def _ids(values, n, label):
    v = tuple(values)
    if len(v) != n or len(set(v)) != n or not all(isinstance(s, str) and s for s in v):
        raise ValueError(f"{label} must be {n} unique nonempty strings")
    return v


def _mask(x, n, q, k):
    m = np.asarray(x)
    if m.dtype.kind != 'b' or m.shape != (n, q) or np.any(m.sum(axis=0) < k):
        raise ValueError("Use a boolean candidate x query mask with >= K eligible candidates per query")
    return _freeze(m)


def _indices(panel, subsets):
    n, pool, _ = panel.readouts.shape
    if subsets is None:
        subsets = [np.arange(pool)] * n
    if len(subsets) != n:
        raise ValueError("Supply one cell-index vector per candidate")
    out = []
    for item in subsets:
        x = np.asarray(item)
        if (x.dtype.kind not in "iu" or x.ndim != 1 or len(x) < 2 or
                np.any(x < 0) or np.any(x >= pool) or len(np.unique(x)) != len(x)):
            raise ValueError("Cell indices must be unique, in bounds, and include >=2 cells")
        out.append(_freeze(x.astype(np.int64, copy=False)))
    return tuple(out)


@dataclass(frozen=True)
class Statistics:
    m2: np.ndarray
    vbar: np.ndarray
    projection_mean: np.ndarray
    projection_variance: np.ndarray
    readout_mean: np.ndarray
    readout_variance: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class FittedState:
    stats: Statistics
    beta: float
    calibration: tuple
    subsets: tuple
    candidate_ids: tuple
    query_ids: tuple
    eligibility: np.ndarray
    ctrl_variance: np.ndarray
    trC: float
    lamC: np.ndarray
    n_ctrl_online: int
    G: int
    dataset: str
    k: int


@dataclass(frozen=True)
class AllocationContext:
    state: FittedState
    weights: np.ndarray
    utility: np.ndarray
    candidate_ids: tuple
    total: int
    cap: int
    active_count: int


@dataclass(frozen=True)
class Ranking:
    candidate_ids: tuple
    query_ids: tuple
    k: int
    weights: np.ndarray
    readout: np.ndarray
    scores: np.ndarray
    memberships: np.ndarray
    eligibility: np.ndarray
    ctrl_sd: np.ndarray
    weighting: str
    beta: float


@dataclass(frozen=True)
class Evaluation:
    p_at_k: float
    utility: float
    precision_by_query_direction: np.ndarray
    utility_by_query_direction: np.ndarray
    reference_memberships: np.ndarray


def _allocation(x, n, total, cap):
    a = np.asarray(x)
    if (a.shape != (n,) or a.dtype.kind not in 'iu' or np.any(a < 0)
            or np.any(a > cap) or sum(map(int, a)) != total):
        raise ValueError("Allocation must be a nonnegative integer vector with exact total and cap")
    return _freeze(a.astype(np.int64))


@dataclass(frozen=True)
class PertRankModel:
    k: int = 25
    beta_grid: tuple = engine.BETA_GRID

    def __post_init__(self):
        _integer(self.k, "k", 1)
        grid = tuple(map(float, self.beta_grid))
        if not grid or not all(0 <= b <= 1 for b in grid):
            raise ValueError("beta_grid must be nonempty and contained in [0,1]")
        object.__setattr__(self, 'beta_grid', grid)

    def fit(self, panel: OnlinePanel, subsets=None, *, beta=None) -> FittedState:
        """Estimate moments on observed cells. beta=None calibrates by split halves."""
        if not isinstance(panel, OnlinePanel):
            raise TypeError("fit requires an OnlinePanel")
        n, pool, q = panel.readouts.shape
        if not n or not q or panel.gram.shape != (n,pool,pool) or panel.projections.shape != (n,pool,len(panel.lamC)):
            raise ValueError("Inconsistent online axes")
        ids = _ids(panel.candidate_ids, n, "candidate_ids")
        queries = _ids(panel.query_ids, q, "query_ids")
        mask = _mask(panel.eligibility, n,q,self.k)
        v = _array(panel.ctrl_variance, (q,), "ctrl_variance")
        lam = _array(panel.lamC, (len(panel.lamC),), "lamC")
        if (np.any(v <= 0) or np.any(lam < 0) or not np.isfinite(panel.trC)
                or panel.trC < 0 or panel.n_ctrl_online < 2 or panel.G < 1):
            raise ValueError("Invalid control moments")
        if panel.target_type == "programs" and panel.covariance_method not in (
                "direct_per_cell_program_scores", "full_control_covariance"):
            raise ValueError("Programs need measured score variance or full covariance")
        idx = _indices(panel, subsets)
        raw = engine.stats_from_subsets(panel, idx)
        if not all(np.isfinite(x).all() for x in vars(raw).values()):
            raise ValueError("Nonfinite observed moments")
        stats = Statistics(*(_freeze(getattr(raw,f.name)) for f in fields(Statistics)))
        cv = {}
        if beta is None:
            if min(map(len,idx)) < 4:
                raise ValueError("Split-half calibration needs >=4 cells; alternatively specify beta")
            cfg = engine.RunConfig(K=self.k,beta_grid=self.beta_grid)
            beta,cv = engine.calibrate_pilot_beta(panel,idx,cfg)
        if not 0 <= float(beta) <= 1:
            raise ValueError("beta must lie in [0,1]")
        return FittedState(stats,float(beta),tuple(cv.items()),idx,ids,queries,mask,
                           _freeze(v),float(panel.trC),_freeze(lam),int(panel.n_ctrl_online),
                           int(panel.G),panel.dataset,self.k)

    pilot = fit

    def weights(self, state: FittedState, weighting="G"):
        if not isinstance(state, FittedState) or state.k != self.k:
            raise ValueError("Use a state fitted at the same k")
        if weighting == "U":
            return _freeze(np.ones(len(state.candidate_ids)))
        if weighting not in ("E","G"):
            raise ValueError("weighting must be U (unit), E (Euclidean) or G (geometry)")
        w = engine.compute_pertrank_weights(state.stats,state,0. if weighting=="E" else state.beta)
        return _freeze(_array(w,(len(state.candidate_ids),),"weights"))

    def allocate(self, state, *, total, cap, policy: str | Callable="BA", weighting="G"):
        """Choose additional counts, not cell indices. cap is the common per-candidate limit."""
        total,cap = _integer(total,"total"),_integer(cap,"cap")
        w = self.weights(state,weighting)
        n = len(w)
        if cap > np.iinfo(np.int64).max or total > n*cap:
            raise ValueError("Impossible budget or cap")
        if policy == "uniform":
            a = engine.balanced_active_allocation(np.ones(n),total,n,cap,state.candidate_ids)
            return _allocation(a,n,total,cap)
        if np.min(state.eligibility.sum(axis=0)) <= self.k:
            raise ValueError("Boundary acquisition needs > K eligible candidates for each query")
        mean_budget = (int(state.stats.counts.sum()) + total) / n
        active = min(n,max(round((.35 if mean_budget <= 25 else .40)*n),self.k+5))
        b_ref = min(int(round(total/active)),cap)
        u = engine.compute_boundary_acquisition(state.stats,w,state,b_ref,self.k,.5)
        u = _freeze(_array(u,(n,),"acquisition"))
        if policy == "BA":
            a = engine.balanced_active_allocation(u,total,active,cap,state.candidate_ids)
        elif policy == "CF":
            a = engine.capped_fractional_allocation(u,total,cap,state.candidate_ids)
        elif callable(policy):
            a = policy(AllocationContext(state,w,u,state.candidate_ids,total,cap,active))
        else:
            raise ValueError("policy must be uniform, BA, CF or a callable")
        return _allocation(a,n,total,cap)

    def refit(self, pilot, panel, subsets, *, allocation):
        """Recompute moments on the expanded sample; never recalibrate beta."""
        if not isinstance(pilot,FittedState) or pilot.k != self.k:
            raise ValueError("Invalid pilot")
        n = len(pilot.candidate_ids)
        a = np.asarray(allocation)
        if a.shape != (n,) or a.dtype.kind not in "iu" or np.any(a<0):
            raise ValueError("Invalid additional counts")
        idx = _indices(panel,subsets)
        if len(idx)!=n or any(len(t)!=len(s)+int(x) or not np.array_equal(t[:len(s)],s)
                              for s,t,x in zip(pilot.subsets,idx,a)):
            raise ValueError("Expanded samples must start with original cells and add exactly the allocation")
        for key in ('candidate_ids','query_ids','dataset','G','n_ctrl_online','trC','lamC',
                    'ctrl_variance','eligibility'):
            if not np.array_equal(getattr(pilot,key),getattr(panel,key)):
                raise ValueError("Changed online coordinate, control or eligibility: "+key)
        return self.fit(panel,idx,beta=pilot.beta)

    def rank(self,state,*,weighting="G",readout=None,eligibility=None,programs=None,
             control_covariance=None,query_ids=None):
        """Score both tails using original, estimator-supplied or linear program readouts."""
        w = self.weights(state,weighting)
        r = state.stats.readout_mean
        n,q = r.shape
        ids,mask,v = state.query_ids,state.eligibility,state.ctrl_variance
        if readout is not None:
            r = _array(readout,(n,q),"readout")
        if programs is not None:
            p = np.asarray(programs,dtype=float)
            if p.ndim!=2 or p.shape[0]!=q or p.shape[1]<1 or not np.isfinite(p).all():
                raise ValueError("programs must have shape query x program")
            cov = _array(control_covariance,(q,q),"control_covariance")
            if not np.allclose(np.diag(cov),v,rtol=1e-5,atol=1e-10):
                raise ValueError("Covariance does not match online query variances")
            r3,v = engine.transform_readouts_with_covariance(r[:,None,:],p,cov)
            r,q = r3[:,0,:],p.shape[1]
            if query_ids is None or eligibility is None:
                raise ValueError("Supply explicit program IDs and eligibility")
            ids,mask = _ids(query_ids,q,"query_ids"),_mask(eligibility,n,q,self.k)
        else:
            if query_ids is not None or control_covariance is not None:
                raise ValueError("query_ids and control_covariance are for program projection")
            if eligibility is not None:
                mask = _mask(eligibility,n,q,self.k)
                if np.any(mask & ~state.eligibility):
                    raise ValueError("Cannot reinstate excluded candidates")
        scores = _array(r*w[:,None],(n,q),"scores")
        members = engine.bidirectional_memberships(scores,self.k,mask)
        return Ranking(state.candidate_ids,ids,self.k,w,_freeze(r),_freeze(scores),
                       _freeze(members),mask,_freeze(np.sqrt(v)),weighting,state.beta)

    @staticmethod
    def evaluate(pred: Ranking, reference: HeldoutReference) -> Evaluation:
        """Measure expected overlap and signed utility; neither value feeds back into fitting."""
        if not isinstance(pred,Ranking) or not isinstance(reference,HeldoutReference):
            raise TypeError("evaluate requires a frozen Ranking and a HeldoutReference")
        if pred.candidate_ids != reference.candidate_ids or pred.query_ids != reference.query_ids:
            raise ValueError("Reference IDs/order differ from predictions")
        r = _array(reference.readouts,pred.scores.shape,"reference")
        ref_pi = engine.bidirectional_memberships(r,pred.k,pred.eligibility)
        precision = (pred.memberships*ref_pi).sum(axis=2)/pred.k
        signed = np.stack((r.T,-r.T),axis=1)/pred.ctrl_sd[:,None,None]
        utility = (pred.memberships*signed).sum(axis=2)/pred.k
        return Evaluation(float(precision.mean()),float(utility.mean()),
                          _freeze(precision),_freeze(utility),_freeze(ref_pi))
