"""Run a synthetic example, or add --fixed-root PATH for a real RPE1 pilot."""
from pathlib import Path
import argparse
import json
import numpy as np

if __package__:
    from . import panel_from_cells, PertRankModel, HeldoutReference
    from .pertrank_model import engine
else:
    from panel_adapter import panel_from_cells
    from pertrank_model import PertRankModel, HeldoutReference, engine


def must_reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("An invalid input was accepted")


def synthetic():
    rng = np.random.default_rng(412)
    n, pool, depth, genes, k = 24, 24, 6, 12, 3
    candidates = tuple(f"c{i}" for i in range(n))
    queries = ("a","b","c","d")
    on, geom = rng.normal(size=(40,genes)), rng.normal(size=(60,genes))
    mean = rng.normal(size=(n,genes)) * rng.uniform(0,1.3,size=(n,1))
    x = mean[:,None,:] + rng.normal(size=(n,pool,genes))
    read = np.eye(genes)[:, [0,4,10,11]]  # two queries outside the eight weight features
    mask = np.ones((n,4),bool)
    mask[0,0] = False
    args = dict(candidate_ids=candidates,weight_features=np.arange(8),n_directions=3)
    panel = panel_from_cells(x,on,geom,query_ids=queries,readout_map=read,eligibility=mask,**args)
    model = PertRankModel(k=k)
    pilot = model.pilot(panel,[np.arange(depth)]*n)  # split-half calibration
    first = model.rank(pilot)
    print("Synthetic pilot: beta =",pilot.beta,"membership totals =",first.memberships.sum(-1).ravel())
    # Nothing outside the observed subset may influence pilot weights or scores.
    observed = panel_from_cells(x[:,:depth],on,geom,query_ids=queries,readout_map=read,eligibility=mask,**args)
    np.testing.assert_allclose(model.rank(model.fit(observed)).scores,first.scores,atol=1e-12)
    # Extension point: policies receive only pilot-derived information.
    def one_extra_for_highest(ctx):
        z=np.full(len(ctx.weights),ctx.total//len(ctx.weights),dtype=int)
        order=np.argsort(ctx.utility)
        z[order[0]]-=1
        z[order[-1]]+=1
        return z

    total=n*4
    def allocation(policy):
        return model.allocate(pilot,total=total,cap=pool-depth,policy=policy,weighting="G")
    for policy in ("uniform","BA","CF",one_extra_for_highest):
        add = allocation(policy)
        if add.sum()!=total or add.max()>pool-depth:
            raise AssertionError("Budget violation")
    must_reject(lambda: allocation(lambda ctx: np.full(n,4.0)))
    must_reject(lambda: allocation(lambda ctx: np.zeros(n,dtype=int)))
    must_reject(lambda: allocation(lambda ctx: np.r_[ctx.total,np.zeros(n-1,dtype=int)]))
    add=allocation("BA")
    samples=[np.arange(depth+extra) for extra in add]
    final=model.refit(pilot,panel,samples,allocation=add)
    must_reject(lambda: model.refit(pilot,panel,[s[::-1] for s in samples],allocation=add))
    pred=model.rank(final,weighting="E")  # allocation geometry and scoring geometry are separate
    custom = final.stats.readout_mean.copy()
    custom[:,0] = 0.  # exact tie covering all eligible candidates in this column
    other=model.rank(final,weighting="E",readout=custom)
    np.testing.assert_allclose(other.weights,pred.weights)
    np.testing.assert_allclose(other.memberships[0,0],mask[:,0]*k/(n-1))
    # Check linear readouts against a direct per-cell program construction.
    p=np.array([[.5,0],[.5,0],[0,.6],[0,-.4]])
    program_ids=("ab","cd")
    valid=np.column_stack((mask[:,0]&mask[:,1],mask[:,2]&mask[:,3]))
    program=model.rank(final,programs=p,control_covariance=np.cov(on @ read,rowvar=False),
                       query_ids=program_ids,eligibility=valid)
    direct=panel_from_cells(x,on,geom,query_ids=program_ids,readout_map=read @ p,
                            eligibility=valid,programs=True,**args)
    matched=model.rank(model.fit(direct,samples,beta=final.beta))
    for field in ("readout","ctrl_sd","weights","scores","memberships"):
        np.testing.assert_allclose(getattr(program,field),getattr(matched,field),atol=1e-12)
    # Only now use simulated independent reference effects.
    ref=(mean+rng.normal(scale=.15,size=mean.shape)) @ read @ p
    must_reject(lambda: model.evaluate(program,HeldoutReference(ref,candidates[::-1],program_ids)))
    result=model.evaluate(program,HeldoutReference(ref,candidates,program_ids))
    print(f"Synthetic program example: P@{k}={result.p_at_k:.6f}, utility={result.utility:.6f}")
    print("Synthetic interface checks passed.")


def real(root):
    data=root/"caches"/"RPE1"
    panel=engine.online_from_npz(data/"genes_online.npz")
    rec=root/"baseline_confirmation"/"RPE1__genes__b30"/"calibration.json"
    cal=json.loads(rec.read_text(encoding="utf-8"))[0]
    n,pool,_=panel.readouts.shape
    rng=np.random.default_rng(cal["seed"])
    permutations=[rng.permutation(pool) for _ in range(n)]
    model=PertRankModel(k=25)
    pilot=model.pilot(panel,[a[:10] for a in permutations],beta=cal["beta"])
    add=model.allocate(pilot,total=20*n,cap=pool-10,policy="BA",weighting="G")
    samples=[p[:10+x] for p,x in zip(permutations,add)]
    final=model.refit(pilot,panel,samples,allocation=add)
    ranking=model.rank(final,weighting="G")
    ref=engine.reference_from_npz(data/"genes_reference.npz")
    ev=model.evaluate(ranking,ref)
    print(f"RPE1 P1, repeat 0, BA GG, P@25={ev.p_at_k:.9f}, utility={ev.utility:.9f}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-root",type=Path,help="Root of the fixed-panel data distribution")
    opts=parser.parse_args()
    synthetic()
    if opts.fixed_root:
        real(opts.fixed_root)
