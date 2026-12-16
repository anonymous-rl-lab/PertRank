"""Offline post hoc allocation-map comparison, fixed panels, BA-GG, B=30.

Run: python -B analysis/assignment.py RESTORED_ROOT OUTDIR [--workers 4]
Only the original pilot, its recorded beta and online cell prefixes enter
allocation and scoring. Reference effects enter only the P@25 evaluation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

K, PILOT, DEPTH, MAPS, BOOT = 25, 10, 30, 128, 10_000
MAP_SEED, BOOT_SEED = 2026121201, 2026121202
PANELS = (("P1","caches","baseline_confirmation",32),
          ("P2","validation_caches","new_target_validation/original",64))
SOURCES = ("RPE1","K562_essential","Jurkat","HepG2")
METRICS = ("guided_minus_uniform","guided_minus_permuted","permuted_minus_uniform")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def fixed_scores(e, panel, subsets, beta):
    stats = e.stats_from_subsets(panel,subsets)
    w = e.compute_pertrank_weights(stats,panel,beta)
    return stats.readout_mean * w[:,None]


def prepare_scores(e, panel, cal, pi, si):
    """Compute a score table from online prefixes only. Never permute cells or effects."""
    n, pool, _ = panel.readouts.shape
    rep, beta = int(cal["repeat"]), cal["beta"]
    rng = np.random.default_rng(cal["seed"])
    order = np.asarray([rng.permutation(pool) for _ in range(n)])
    check(e.array_hash(order)==cal["sample_hash"] and
          e.array_hash(order[:,:PILOT])==cal["pilot_hash"],"Changed pilot or sample")
    pilot = e.stats_from_subsets(panel,order[:,:PILOT])
    w = e.compute_pertrank_weights(pilot,panel,beta)
    total = n*(DEPTH-PILOT)
    active = max(round(.40*n),K+5)
    cap = pool-PILOT
    b_ref = min(round(total/active),cap)
    u = e.compute_boundary_acquisition(pilot,w,panel,b_ref,K,.5)
    guided = e.balanced_active_allocation(u,total,active,cap,panel.candidate_ids)
    uniform = np.full(n,DEPTH-PILOT,dtype=np.int64)
    maps_rng = np.random.default_rng(np.random.SeedSequence([MAP_SEED,pi,si,rep]))
    maps = np.stack([maps_rng.permutation(guided) for _ in range(MAPS)])
    assignments = np.vstack((guided,uniform,maps))
    check(np.all(assignments.sum(axis=1)==total) and assignments.min()>=0
          and assignments.max()<=cap and np.all(np.sort(maps,axis=1)==np.sort(guided)),
          "Allocation multiset, budget or cap failure")
    # Every row of each score matrix uses that candidate's own observed prefix.
    distinct = np.unique(assignments)
    lookup = np.stack([pilot.readout_mean*w[:,None] if inc==0 else
                       fixed_scores(e,panel,order[:,:PILOT+inc],beta) for inc in distinct])
    idx = np.searchsorted(distinct,assignments)
    check(np.isfinite(lookup).all(),"Nonfinite score table")
    if rep==0:
        direct = fixed_scores(e,panel,[p[:PILOT+x] for p,x in zip(order,maps[0])],beta)
        check(e.array_hash(direct)==e.array_hash(lookup[idx[2],np.arange(n)]),
              "First map disagrees with direct variable-depth prediction")
    return assignments, lookup, idx


def fast_p25(y, eligible, ref_pi):
    """y: map x candidate x query. Exact, uniform boundary-tie inclusion."""
    tq = np.ascontiguousarray(y.transpose(0,2,1))
    mask = eligible.T[None,:,:]
    total = np.zeros(len(tq),dtype=float)
    for d, sign in enumerate((1.,-1.)):
        s = np.where(mask,sign*tq,-np.inf)
        cut = np.partition(s,-K,axis=-1)[:,:,-K,None]
        higher, tied = s>cut, s==cut
        need = K-higher.sum(axis=2)
        frac = need/tied.sum(axis=2)
        ref = ref_pi[:,d,:]
        hits = np.einsum("bqn,qn->bq",higher,ref) + frac*np.einsum("bqn,qn->bq",tied,ref)
        total += hits.mean(axis=1)
    return total/(2*K)


def process(job):
    root, pi, si = job
    sys.path.insert(0,str(root/"engine"))
    import fixed_target_engine as e
    pid,cache,records,nrep = PANELS[pi]
    ds = SOURCES[si]
    d = root/records/(ds+"__genes__b30")
    c = root/cache/ds
    panel = e.online_from_npz(c/"genes_online.npz")
    panel.validate(K)
    n,pool,q = panel.readouts.shape
    cals = json.loads((d/"calibration.json").read_text(encoding="utf-8"))
    check(q==50 and [r["repeat"] for r in cals]==list(range(nrep)),"Incomplete fixed panel")
    with (d/"results.csv").open(encoding="utf-8-sig",newline="") as f:
        records = {(int(r["repeat"]),r["method"]):r for r in csv.DictReader(f)}
    rows, draws, errors = [], [], []
    ref = None
    for cal in cals:
        rep = int(cal["repeat"])
        a, table, index = prepare_scores(e,panel,cal,pi,si)
        scores = table[index[:3],np.arange(n)]
        for j,arm in enumerate(("BA_GeomA_GeomS","Unif_PR_samepilot")):
            rec = records[rep,arm]
            check(e.array_hash(a[j])==rec["allocation_hash"] and
                  e.array_hash(scores[j])==rec["prediction_hash"] and
                  rec["sample_hash"]==cal["sample_hash"] and
                  float(rec["beta_score"])==cal["beta"],"Archived arm hash or beta mismatch")
        if ref is None:
            ref = e.reference_from_npz(c/"genes_reference.npz")
            check(panel.candidate_ids==ref.candidate_ids and panel.query_ids==ref.query_ids,
                  "Reference ID mismatch")
            ref_pi = e.bidirectional_memberships(ref.readouts,K,panel.eligibility)
        values = np.concatenate([fast_p25(table[part,np.arange(n)],panel.eligibility,ref_pi)
                                 for part in np.array_split(index,9)])
        for j,arm in enumerate(("BA_GeomA_GeomS","Unif_PR_samepilot")):
            errors.append(abs(values[j]-float(records[rep,arm]["p_at_25"])))
        if rep==0:
            direct = e.expected_bidirectional_p_at_k(scores[2],ref.readouts,K,panel.eligibility)
            errors.append(abs(values[2]-direct))
        check(max(errors)<1e-12,"P@25 scorer mismatch")
        guided, unif, perm = values[0], values[1], values[2:].mean()
        deltas = 100*np.array([guided-unif,guided-perm,perm-unif])
        check(abs(deltas[0]-deltas[1]-deltas[2])<1e-12,"Decomposition failure")
        key = dict(panel=pid,source=ds,repeat=rep)
        rows.append(dict(**key,candidates=n,pool_cap=pool,beta=cal["beta"],
                         guided_p25=guided,uniform_p25=unif,permuted_p25=perm,
                         **{k+"_pp":x for k,x in zip(METRICS,deltas)},
                         permuted_mcse_pp=100*values[2:].std(ddof=1)/np.sqrt(MAPS),
                         maps=MAPS,maps_sha256=e.array_hash(a[2:]),
                         pilot_sha256=cal["pilot_hash"],cell_order_sha256=cal["sample_hash"]))
        draws.extend(dict(**key,draw=i,permuted_p25=v) for i,v in enumerate(values[2:]))
    print(pid,ds,len(rows),"inputs;",len(draws),"maps; max score discrepancy:",max(errors),flush=True)
    return rows,draws,max(errors)


def summarize(rows):
    """Paired input resampling, within each source. Fixed candidate maps, pools and queries."""
    rng = np.random.default_rng(BOOT_SEED)
    keys = ["guided_p25","uniform_p25","permuted_p25"]+[m+"_pp" for m in METRICS]
    summary = []
    for pid,_,_,nrep in PANELS:
        pts,boots,vars_mc = [],[],[]
        for source in (*SOURCES,"ALL"):
            if source!="ALL":
                sub = [x for x in rows if x["panel"]==pid and x["source"]==source]
                check([x["repeat"] for x in sub]==list(range(nrep)),"Missing paired repeat")
                x = np.asarray([[r[k] for k in keys] for r in sub])
                indices = rng.integers(0,nrep,size=(BOOT,nrep))
                pt, b = x.mean(axis=0),x[indices].mean(axis=1)
                var = sum(r["permuted_mcse_pp"]**2 for r in sub)/(nrep*nrep)
                pts.append(pt);boots.append(b);vars_mc.append(var)
                count = nrep
            else:
                pt,b = np.mean(pts,axis=0),np.mean(boots,axis=0)
                var = sum(vars_mc)/(len(SOURCES)**2)
                count = nrep*len(SOURCES)
            check(np.max(np.abs(b[:,3]-b[:,4]-b[:,5]))<1e-10,"Bootstrap pairing failure")
            lo,hi = np.quantile(b,[.025,.975],axis=0)
            row = dict(panel=pid,source=source,paired_inputs=count,maps_per_input=MAPS,
                       **dict(zip(keys,pt)),permuted_mcse_pp=np.sqrt(var))
            for j,name in enumerate(METRICS,3):
                row[name+"_lower95_pp"] = lo[j]
                row[name+"_upper95_pp"] = hi[j]
            summary.append(row)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("outdir",type=Path)
    p.add_argument("--workers",type=int,default=4,choices=range(1,5))
    args = p.parse_args()
    jobs = [(args.root.resolve(),pi,si) for pi in range(2) for si in range(4)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        parts = list(executor.map(process,jobs))
    rows = [r for records,_,_ in parts for r in records]
    draws = [d for _,results,_ in parts for d in results]
    check(len(rows)==384 and len(draws)==49152,"Unexpected number of records")
    summary = summarize(rows)
    args.outdir.mkdir(parents=True,exist_ok=True)
    write_csv(args.outdir/"assignment.csv",summary)
    write_csv(args.outdir/"assignment_repeats.csv",rows)
    write_csv(args.outdir/"assignment_draws.csv",draws)
    meta = dict(design="post hoc BA-GG assignment comparison; both fixed gene panels",
                K=K,pilot_depth=PILOT,mean_depth=DEPTH,maps_per_input=MAPS,
                mapping_seed=MAP_SEED,panel_order=[x[0] for x in PANELS],source_order=SOURCES,
                map_rng="default_rng(SeedSequence([mapping_seed,panel_index,source_index,repeat])); zero-based",
                bootstrap_seed=BOOT_SEED,bootstrap_draws=BOOT,paired_inputs=len(rows),maps=len(draws),
                checked_archived_arms=len(rows)*2,first_map_direct_checks=len(parts),
                max_absolute_score_error=max(p[2] for p in parts),numpy_version=np.__version__)
    (args.outdir/"assignment_checks.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps([s for s in summary if s["source"]=="ALL"],indent=2))


if __name__=="__main__":
    main()
