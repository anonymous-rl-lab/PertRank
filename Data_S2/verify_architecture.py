"""Validate the public model interface on frozen fixed-target B=30 workloads.
Usage: python -B verify_architecture.py INPUT_ROOT OUTPUT [--model-dir MODEL_DIR] [--quick]
INPUT_ROOT contains restored original files (see fixed/run.py). No source writes.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

K = 25
B = 30
B1 = 10
SOURCES = ("RPE1", "K562_essential", "Jurkat", "HepG2")
PANELS = (("P1", "caches", "baseline_confirmation", 32),
          ("P2", "validation_caches", "new_target_validation/original", 64))
LABELS = {"E": "Eucl", "G": "Geom"}
UNIFORM = {"U":"Unif_Unw", "E":"Unif_Eucl", "G":"Unif_PR_samepilot"}

def check(condition, detail):
    if not condition:
        raise AssertionError(detail)

def digest(data):
    """Match the archived digest convention, independently of model internals."""
    arr = np.ascontiguousarray(data)
    h = hashlib.sha256()
    for chunk in (str(arr.shape).encode(), arr.dtype.str.encode(), arr.tobytes()):
        h.update(chunk)
    return h.hexdigest()

def expected_membership(y, eligible):
    """Vectorized independent scorer: sort eligible values, prorate boundary mass."""
    signed = np.stack([y.T, -y.T], axis=1)
    pool = np.where(eligible.T[:, None, :], signed, -np.inf)
    threshold = np.sort(pool, axis=-1)[:, :, -K, None]
    higher, tied = pool > threshold, pool == threshold
    frac = (K - higher.sum(axis=-1, keepdims=True)) / tied.sum(axis=-1, keepdims=True)
    return higher + frac * tied

def evaluate_record(model, trial, ref, reference_pi, panel):
    pred, rec, prefix = trial
    result = model.evaluate(pred, ref)
    expected = expected_membership(pred.scores, panel.eligibility)
    check(np.array_equal(pred.memberships, expected), prefix + " prediction membership")
    check(np.array_equal(result.reference_memberships, reference_pi), prefix + " reference membership")
    d = np.stack((ref.readouts.T, -ref.readouts.T), axis=1)
    d /= np.sqrt(panel.ctrl_variance)[:,None,None]
    rate = (expected * reference_pi).sum(axis=2).mean() / K
    response = (expected * d).sum(axis=2).mean() / K
    p_err = max(abs(rate - result.p_at_k), abs(result.p_at_k-float(rec["p_at_25"])))
    u_err = max(abs(response-result.utility), abs(result.utility-float(rec["response_utility"])))
    check(p_err < 1e-12 and u_err < 1e-12, (prefix,p_err,u_err))
    return dict(p_at_25=result.p_at_k, utility=result.utility,
                p_error=p_err, utility_error=u_err,
                boundary_ties=int(np.any((expected>0)&(expected<1),axis=2).sum()),
                allocation_sha256=rec["allocation_hash"], prediction_sha256=rec["prediction_hash"])

def load_rows(folder):
    with open(folder/"results.csv", "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {(int(row["repeat"]),row["method"]): row for row in rows}
    check(len(rows)==len(data), "Duplicate archived arm")
    return data

def save_table(path, rows):
    with open(path,"w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def verify_candidate_targets(panel,ref):
    check(panel.candidate_ids==ref.candidate_ids and panel.query_ids==ref.query_ids,"Axes do not match")
    check(len(panel.query_ids)==50,"Expected 50 queries")
    check(np.all(panel.eligibility.sum(axis=0)>K),"Insufficient eligible pool")

def verify_sample(panel,cal):
    n,cap,_ = panel.readouts.shape
    rng=np.random.default_rng(cal["seed"])
    perm=np.array([rng.permutation(cap) for _ in range(n)])
    check(digest(perm)==cal["sample_hash"] and digest(perm[:,:B1])==cal["pilot_hash"],
          "Pilot/sample order hash mismatch")
    return perm

def verify_plan(parent, args, model, e):
    pid, cache, run, expected_repeats = parent
    results, plug = [], []
    for ds in SOURCES:
        folder = args.inputs / run / (ds+"__genes__b30")
        folder_cache = args.inputs / cache / ds
        panel = e.online_from_npz(folder_cache/"genes_online.npz")
        n, cap, q = panel.readouts.shape
        calibrations = json.loads((folder/"calibration.json").read_text(encoding="utf-8"))
        archived = load_rows(folder)
        check(len(calibrations)==expected_repeats and len(archived)==11*expected_repeats, "Incomplete plan")
        ref = None
        for cal in (calibrations[:1] if args.quick else calibrations):
            rep = int(cal["repeat"])
            perm = verify_sample(panel,cal)
            pilot_cells = [p[:B1] for p in perm]
            pilot = model.pilot(panel,pilot_cells,beta=cal["beta"])
            frozen = []
            for arm, allocation, prediction in predict(model,panel,perm,pilot,cal):
                prefix = f"{pid}/{ds}/{rep}/{arm}"
                rec = archived[rep,arm]
                check(int(rec["B1"])==B1 and int(rec["B_bar"])==B and int(rec["K"])==K, prefix)
                check(rec["sample_hash"]==cal["sample_hash"],prefix+" permutation")
                check(np.issubdtype(allocation.dtype,np.integer) and allocation.shape==(n,)
                      and allocation.min()>=0 and allocation.max()<=cap-B1
                      and allocation.sum()==n*(B-B1)==int(rec["total_stage2_cells"])
                      and n*B==int(rec["total_cells"]),prefix+" budget")
                check(digest(allocation)==rec["allocation_hash"],prefix+" allocation digest")
                check(digest(prediction.scores)==rec["prediction_hash"],prefix+" prediction digest")
                frozen.append((prediction,rec,prefix))
            check(len(frozen)==11 and len({rec["method"] for _,rec,_ in frozen})==11,"Incomplete arm set")
            if ref is None:
                ref = e.reference_from_npz(folder_cache/"genes_reference.npz")
                verify_candidate_targets(panel,ref)
                ref_pi = expected_membership(ref.readouts,panel.eligibility)
            for trial in frozen:
                row = dict(panel=pid,source=ds,repeat=rep,method=trial[1]["method"],
                           pilot_beta=cal["beta"], sample_sha256=cal["sample_hash"])
                row.update(evaluate_record(model,trial,ref,ref_pi,panel))
                results.append(row)
            if rep==0:
                plug.append(dict(panel=pid,source=ds,**test_extensions(model,panel,perm,pilot,cal,ref)))
        print(pid,ds,len(frozen)*(1 if args.quick else expected_repeats),"archive records verified",flush=True)
    return results,plug

def predict(model,panel,perm,pilot,cal):
    n,cap,_ = panel.readouts.shape
    # One pooled uniform fit at depth 30 with the archived pilot beta.
    uni = model.allocate(pilot,total=n*(B-B1),cap=cap-B1,policy='uniform',weighting='E')
    check(np.all(uni==B-B1),"Uniform allocation was not uniform")
    fitted = model.fit(panel,[p[:B] for p in perm],beta=cal["beta"])
    check(np.all(fitted.stats.counts==B),"Uniform fit counts")
    for weight,arm in UNIFORM.items():
        yield arm,uni,model.rank(fitted,weighting=weight)
    for policy in ["BA","CF"]:
        for a in ['E','G']:
            add=model.allocate(pilot,total=n*(B-B1),cap=cap-B1,policy=policy,weighting=a)
            subsets=[perm[j,:B1+int(x)] for j,x in enumerate(add)]
            final=model.refit(pilot,panel,subsets,allocation=add)
            check(np.array_equal(final.stats.counts,B1+add),"Pooled input counts")
            for s in ['E','G']:
                arm=f"{policy}_{LABELS[a]}A_{LABELS[s]}S"
                yield arm,add,model.rank(final,weighting=s)

def test_extensions(model,panel,perm,pilot,cal,ref):
    """Counterfactual deterministic API fixtures, not scientific comparisons."""
    n,cap,_=panel.readouts.shape
    # Recover a documented grid choice on the first paired repeat per source.
    recal=model.pilot(panel,[p[:B1] for p in perm],beta=None)
    def custom(ctx):
        # Deliberately nonuniform: add one to candidate 0 and remove one from 1.
        check(tuple(ctx.candidate_ids)==panel.candidate_ids,"Candidate order")
        z=np.full(len(ctx.candidate_ids),ctx.total//len(ctx.candidate_ids),dtype=np.int64)
        z[0]+=1
        z[1]-=1
        return z
    def alloc(policy):
        return model.allocate(pilot,total=n*(B-B1),cap=cap-B1,policy=policy,weighting='E')
    adds=alloc(custom)
    target=np.full(n,B-B1,dtype=np.int64)
    target[:2]+=[1,-1]
    check(np.array_equal(adds,target),"User-defined allocation ignored")
    pooled=model.refit(pilot,panel,[perm[j,:B1+int(x)] for j,x in enumerate(adds)],allocation=adds)
    check(np.array_equal(pooled.stats.counts,target+B1),"User allocation not pooled")
    try:
        alloc(lambda ctx: np.zeros(n,dtype=np.int64))
    except (ValueError,AssertionError):
        rejected=True
    else:
        rejected=False
    check(rejected,"Accepted an under-budget allocation")
    original=model.rank(pooled,weighting="G")
    external=np.negative(pooled.stats.readout_mean)
    external[:,0]=0.0
    mask=panel.eligibility.copy()
    mask[0,0]=False
    changed=model.rank(pooled,weighting='G',readout=external,eligibility=mask)
    check(np.array_equal(changed.weights,original.weights),"External readout changed weights")
    check(np.array_equal(changed.scores,external*original.weights[:,None]),"Dropped external readout")
    check(np.array_equal(changed.memberships,expected_membership(external*original.weights[:,None],mask)),
          "Expected fractional inclusion under ties or explicit mask failed")
    second=model.rank(pooled,weighting="G")
    check(np.array_equal(original.scores,second.scores),"External readout mutated state")
    # Recalibration checked by comparison of the exact pilot predictions.
    a=model.rank(pilot,weighting="G")
    b=model.rank(recal,weighting="G")
    check(np.array_equal(a.scores,b.scores),"Pilot recalibration disagrees")
    return dict(pilot_beta=cal["beta"],pilot_recalibration_same_scores=True,
                callback_allocation_and_refit=True,invalid_allocation_rejected=True,
                external_readout_fixed_weights=True,tie_and_eligibility=True,
                immutable_default_prediction=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model-dir",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--quick",action="store_true",help="Only the first repeat per panel and source")
    args=parser.parse_args()
    sys.path.insert(0,str(args.model_dir.resolve()))
    from pertrank_model import PertRankModel,engine as e
    model=PertRankModel(k=K)
    results,plug=[],[]
    for parent in PANELS:
        r,p=verify_plan(parent,args,model,e)
        results.extend(r)
        plug.extend(p)
    totals={kind:sum(r["method"].startswith(kind) for r in results) for kind in ('Unif','BA','CF')}
    summary=dict(scope='first_repeat' if args.quick else 'all_repeats',panels=2,sources=4,
        paired_inputs=len(results)//11,records=len(results),
        method_records=totals,verified_archive_hashes_and_budget=len(results),
        verified_independent_memberships=len(results),extension_cases=len(plug),
        max_abs_precision_error=max(r["p_error"] for r in results),
        max_abs_utility_error=max(r["utility_error"] for r in results),
        prediction_lists_with_boundary_ties=sum(r["boundary_ties"] for r in results),
        prediction_lists=100*len(results))
    check(len(results)==(88 if args.quick else 4224),"Wrong record count")
    args.output.mkdir(exist_ok=True,parents=True)
    prefix="api_quick_" if args.quick else "api_"
    save_table(args.output/(prefix+'records.csv'),results)
    save_table(args.output/(prefix+'extensions.csv'),plug)
    text=json.dumps(summary,ensure_ascii=False,indent=2)
    (args.output/(prefix+'summary.json')).write_text(text+'\n',encoding='utf-8')
    print(text,flush=True)

if __name__=="__main__":
    main()
