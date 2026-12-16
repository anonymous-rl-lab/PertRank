#!/usr/bin/env python3
"""One frozen exploratory recovery scenario, using original H5AD obs counts.

Only the recovery model changes. The BA priority, active fraction, pilot,
calibration, control geometry, scoring and references stay as archived.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,csv,json,hashlib,sys,time,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE=Path(__file__).resolve().parent
DEFAULT_ROOT=HERE.parents[3]/'Data_S2'
SOURCES=('RPE1','K562_essential','Jurkat','HepG2')
PANELS=(('P1','caches','baseline_confirmation',32),('P2','validation_caches','new_target_validation/original',64))
SEED=2026121401;BOOT_SEED=2026121402;K=25;B1=10;B=30
ARM_LABELS=('EE','GE','EG','GG','UniformG')

def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)

def fast_p25(y,eligible,ref_pi):
    """Vectorized expected boundary-tie inclusion, checked against original API."""
    tq=np.ascontiguousarray(y.transpose(0,2,1));mask=eligible.T[None,:,:]
    total=np.zeros(len(tq),dtype=float)
    for d,sign in enumerate((1.,-1.)):
        s=np.where(mask,sign*tq,-np.inf)
        cut=np.partition(s,-K,axis=-1)[:,:,-K,None]
        higher,tied=s>cut,s==cut
        frac=(K-higher.sum(axis=2))/tied.sum(axis=2)
        ref=ref_pi[:,d,:]
        hits=np.einsum('bqn,qn->bq',higher,ref)+frac*np.einsum('bqn,qn->bq',tied,ref)
        total+=hits.mean(axis=1)
    return total/(2*K)

def prefix_score_tables(e,panel,order,beta):
    """Exact sample moments for every prefix, vectorized without fitting to labels."""
    n,pool,q=panel.readouts.shape
    ar=np.arange(n)[:,None]
    gram=panel.gram[np.arange(n)[:,None,None],order[:,:,None],order[:,None,:]]
    total=np.diagonal(gram.cumsum(axis=1).cumsum(axis=2),axis1=1,axis2=2)
    trace=np.diagonal(gram,axis1=1,axis2=2).cumsum(axis=1)
    b=np.arange(1,pool+1,dtype=float)[None,:]
    y=panel.readouts[ar,order];p=panel.projections[ar,order]
    ym=y.cumsum(axis=1)/b[:,:,None]
    pm=p.cumsum(axis=1)/b[:,:,None]
    with np.errstate(divide='ignore',invalid='ignore'):
        vb=(trace-total/b)/((b-1)*panel.G)
        pv=(np.square(p).cumsum(axis=1)-b[:,:,None]*pm**2)/(b[:,:,None]-1)
    m2=total/(b*b*panel.G)
    tables=[]
    for bet in (0.,float(beta)):
        a=m2-bet*np.square(pm).sum(axis=2)/panel.G
        nu=vb/b+panel.trC/(panel.G*panel.n_ctrl_online)-bet*(pv.sum(axis=2)/(panel.G*b)+panel.lamC.sum()/(panel.G*panel.n_ctrl_online))
        w=np.where(a>0,np.clip(1-nu/np.maximum(a,1e-15),0,1),0)
        tables.append((ym*w[:,:,None]).transpose(1,0,2))
    tables=np.stack(tables) # scoring, final-depth-minus-one, candidate, query
    # Exclude depth-one rows, which are never used.
    tables[:,0,:,:]=0
    assert np.isfinite(tables[:,B1-1:]).all()
    return tables

def choose_capture(keys,active,total):
    # keys: per-candidate remaining slots; all slots within a candidate share
    # the original observed recovery weight. A policy chooses the active set.
    n,cap=keys.shape
    masked=np.where(active[:,None],keys,np.inf)
    chosen=np.argpartition(masked.ravel(),total-1)[:total]
    if not np.isfinite(masked.ravel()[chosen]).all():raise ValueError('Insufficient active capacity')
    out=np.bincount(chosen//cap,minlength=n).astype(np.int64)
    assert out.sum()==total and out.max()<=cap and np.all(out[~active]==0)
    return out

def process(job):
    root,outdir,pi,si,limit,draws=job
    sys.path.insert(0,str(root/'engine'))
    import fixed_target_engine as e
    pid,cache,recorddir,full_reps=PANELS[pi];source=SOURCES[si]
    panel=e.online_from_npz(root/cache/source/'genes_online.npz');panel.validate(K)
    n,pool,q=panel.readouts.shape;cap=pool-B1;total=(B-B1)*n
    with (HERE/'metadata'/f'{source}_capture_counts.csv').open() as f:
        counts={r['candidate']:int(r['original_observed_cells']) for r in csv.DictReader(f)}
    observed=np.asarray([counts[x] for x in panel.candidate_ids],float)
    rates=observed/observed.mean()
    assert np.all(rates>0)
    cals=json.loads((root/recorddir/(source+'__genes__b30')/'calibration.json').read_text())
    with (root/recorddir/(source+'__genes__b30')/'results.csv').open() as f:
        archived={(int(r['repeat']),r['method']):r for r in csv.DictReader(f)}
    nrep=full_reps if limit is None else min(limit,full_reps)
    rows=[];draw_rows=[];alloc_rows=[];hashes=[];direct_errors=[];reference=None
    selected_counts=np.zeros(n,dtype=int)
    for cal in cals[:nrep]:
        rep=int(cal['repeat']);beta=float(cal['beta'])
        rng=np.random.default_rng(int(cal['seed']))
        order=np.stack([rng.permutation(pool) for _ in range(n)])
        assert e.array_hash(order)==cal['sample_hash']
        pilot=e.stats_from_subsets(panel,order[:,:B1])
        active=max(round(.40*n),K+5);b_ref=min(round(total/active),cap)
        ideal=[]
        for bet in (0.,beta):
            w=e.compute_pertrank_weights(pilot,panel,bet)
            utility=e.compute_boundary_acquisition(pilot,w,panel,b_ref,K,.5)
            ideal.append(e.balanced_active_allocation(utility,total,active,cap,panel.candidate_ids))
        ideal=np.stack(ideal+[np.full(n,B-B1,dtype=int)])
        selected_counts+=ideal[1]>0
        masks=np.stack([ideal[0]>0,ideal[1]>0,np.ones(n,bool)])
        recovery_rng=np.random.default_rng(np.random.SeedSequence([SEED,pi,si,rep]))
        capture=[]
        for draw in range(draws):
            keys=-np.log(np.maximum(recovery_rng.random((n,cap)),np.finfo(float).tiny))/rates[:,None]
            capture.append(np.stack([choose_capture(keys,mask,total) for mask in masks]))
        capture=np.stack(capture)
        tables=prefix_score_tables(e,panel,order,beta)
        # Ideal and simulated predictions are formed without reference access.
        def predict(a):
            ix=np.arange(n)
            return np.stack([tables[0,a[0]+B1-1,ix],tables[0,a[1]+B1-1,ix],tables[1,a[0]+B1-1,ix],tables[1,a[1]+B1-1,ix],tables[1,a[2]+B1-1,ix]])
        ideal_scores=predict(ideal)
        random_scores=np.stack([predict(a) for a in capture])
        # Direct-cell verification checks moments, clipping and variable depths.
        if rep==0:
            a=capture[0,1];s=e.stats_from_subsets(panel,[order[j,:B1+a[j]] for j in range(n)])
            exact=s.readout_mean*e.compute_pertrank_weights(s,panel,beta)[:,None]
            error=float(np.max(np.abs(exact-random_scores[0,3])))
            direct_errors.append(error)
            if error>2e-11:raise AssertionError(f'Prefix scorer differs from direct {error}')
        hashes.append({'panel':pid,'source':source,'repeat':rep,'sample_hash':cal['sample_hash'],'pilot_hash':cal['pilot_hash'],'capture_counts_hash':e.array_hash(capture),'capture_scores_hash':e.array_hash(random_scores),'ideal_alloc_hash':e.array_hash(ideal)})
        # Held-out values are loaded only after predictions for this repeat exist.
        if reference is None:
            reference=e.reference_from_npz(root/cache/source/'genes_reference.npz')
            assert reference.candidate_ids==panel.candidate_ids and reference.query_ids==panel.query_ids
            ref_pi=e.bidirectional_memberships(reference.readouts,K,panel.eligibility)
        ip=fast_p25(ideal_scores,panel.eligibility,ref_pi)
        rp=fast_p25(random_scores.reshape((-1,n,q)),panel.eligibility,ref_pi).reshape(draws,5)
        methods=('BA_EuclA_EuclS','BA_GeomA_EuclS','BA_EuclA_GeomS','BA_GeomA_GeomS','Unif_PR_samepilot')
        for j,method in enumerate(methods):
            if abs(ip[j]-float(archived[rep,method]['p_at_25']))>1e-12:raise AssertionError('Ideal P@25 changed')
        for draw,values in enumerate(rp):
            rec={'panel':pid,'source':source,'repeat':rep,'capture_draw':draw}
            rec.update({label+'_p25':float(v) for label,v in zip(ARM_LABELS,values)})
            draw_rows.append(rec)
            for ai,label in enumerate(('BA_E','BA_G','All_candidates')):
                a=capture[draw,ai];s=a[masks[ai]]
                alloc_rows.append({'panel':pid,'source':source,'repeat':rep,'capture_draw':draw,'allocation':label,'total_stage2_cells':int(a.sum()),'total_cells':int(a.sum()+B1*n),'active_candidates':int(masks[ai].sum()),'minimum_active_increment':int(s.min()),'maximum_active_increment':int(s.max()),'mean_active_increment':float(s.mean()),'sd_active_increment':float(s.std()),'zero_active_fraction':float(np.mean(s==0)),'cap_fraction':float(np.mean(s==cap))})
        values=rp.mean(axis=0)
        rec={'panel':pid,'source':source,'repeat':rep,'n_candidates':n,'pool_cap':pool,'beta':beta,'capture_draws':draws}
        for j,label in enumerate(ARM_LABELS):
            rec['ideal_'+label+'_p25']=float(ip[j]);rec['recovery_'+label+'_p25']=float(values[j])
        delta=100*np.column_stack([rp[:,3]-rp[:,4],rp[:,3]-rp[:,0],rp[:,1]-rp[:,0],rp[:,3]-rp[:,2]])
        for j,label in enumerate(('workflow','geometry','allocation_given_E','allocation_given_G')):
            rec[label+'_pp']=float(delta[:,j].mean());rec[label+'_mcse_pp']=float(delta[:,j].std(ddof=1)/np.sqrt(draws))
        rec['ideal_workflow_pp']=float(100*(ip[3]-ip[4]));rec['workflow_change_pp']=rec['workflow_pp']-rec['ideal_workflow_pp']
        rec['GG_change_pp']=float(100*(values[3]-ip[3]));rec['uniform_change_pp']=float(100*(values[4]-ip[4]))
        rows.append(rec)
    target=outdir/f'{pid}_{source}';target.mkdir(parents=True,exist_ok=True)
    write_csv(target/'repeats.csv',rows);write_csv(target/'capture_draws.csv',draw_rows);write_csv(target/'allocation_diagnostics.csv',alloc_rows)
    write_csv(target/'hashes.csv',hashes)
    write_csv(target/'abundance.csv',[{'source':source,'candidate':c,'original_observed_cells':int(observed[j]),'relative_recovery_weight':float(rates[j]),'BA_G_selected_inputs':int(selected_counts[j]),'input_repeats':nrep} for j,c in enumerate(panel.candidate_ids)])
    report={'panel':pid,'source':source,'input_repeats':nrep,'capture_draws':draws,'candidate_count':n,'observed_count_min':int(observed.min()),'observed_count_median':float(np.median(observed)),'observed_count_max':int(observed.max()),'observed_log_count_sd':float(np.log(observed).std()),'direct_score_max_abs_error':max(direct_errors),'ideal_matches_archived_p25':True,'exact_total_budget':True,'workflow_mean_pp':float(np.mean([r['workflow_pp'] for r in rows])),'geometry_mean_pp':float(np.mean([r['geometry_pp'] for r in rows]))}
    (target/'checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return rows,draw_rows,alloc_rows,report

def summarize(rows,outdir):
    rng=np.random.default_rng(BOOT_SEED);metrics=('workflow_pp','geometry_pp','allocation_given_E_pp','allocation_given_G_pp','ideal_workflow_pp','workflow_change_pp','GG_change_pp','uniform_change_pp')
    summary=[]
    for pid in sorted({r['panel'] for r in rows}):
        points=[];boots=[];mc=[]
        ss=[s for s in SOURCES if any(r['panel']==pid and r['source']==s for r in rows)]
        for source in ss:
            sub=[r for r in rows if r['panel']==pid and r['source']==source]
            x=np.array([[r[m] for m in metrics] for r in sub]);n=len(x)
            indices=rng.integers(0,n,size=(10000,n));b=x[indices].mean(axis=1);pt=x.mean(axis=0)
            v=sum(r['workflow_mcse_pp']**2 for r in sub)/(n*n)
            points.append(pt);boots.append(b);mc.append(v)
            lo,hi=np.quantile(b,[.025,.975],axis=0)
            summary.append({'panel':pid,'source':source,'inputs':n,'capture_draws_per_input':sub[0]['capture_draws'],'workflow_mcse_pp':np.sqrt(v),**{m:float(pt[j]) for j,m in enumerate(metrics)},**{m+'_lower95':float(lo[j]) for j,m in enumerate(metrics)},**{m+'_upper95':float(hi[j]) for j,m in enumerate(metrics)}})
        pt=np.mean(points,axis=0);b=np.mean(boots,axis=0);lo,hi=np.quantile(b,[.025,.975],axis=0)
        summary.append({'panel':pid,'source':'ALL','inputs':sum(r['panel']==pid for r in rows),'capture_draws_per_input':sub[0]['capture_draws'],'workflow_mcse_pp':np.sqrt(sum(mc)/len(mc)**2),**{m:float(pt[j]) for j,m in enumerate(metrics)},**{m+'_lower95':float(lo[j]) for j,m in enumerate(metrics)},**{m+'_upper95':float(hi[j]) for j,m in enumerate(metrics)}})
    write_csv(outdir/'summary.csv',summary)
    return summary

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    ap.add_argument('--stage',choices=('smoke','full'),required=True)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--out',type=Path,default=Path('recovery_replay'),
                    help='New output base; run smoke then full with the same path')
    a=ap.parse_args()
    base=a.out.resolve()
    if a.stage=='full':
        gate=json.loads((base/'smoke/gate.json').read_text())
        if not gate['continue']:raise RuntimeError('Frozen continuation criterion not met')
    outdir=base/a.stage
    outdir.mkdir(exist_ok=False,parents=True)
    data_root=a.root.resolve()
    with tempfile.TemporaryDirectory(dir=base,prefix='recovery-inputs-') as tmp:
        if a.stage=='full' and not (data_root/'validation_caches/RPE1/genes_online.npz').exists():
            import importlib.util
            spec=importlib.util.spec_from_file_location('data_s2_restore',data_root/'run.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.restore(Path(tmp));data_root=Path(tmp)
        jobs=[(data_root,outdir,pi,si,4 if a.stage=='smoke' else None,8 if a.stage=='smoke' else 16) for pi in ([0] if a.stage=='smoke' else [0,1]) for si in ([0,1] if a.stage=='smoke' else range(4))]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:parts=list(ex.map(process,jobs))
    rows=[r for part in parts for r in part[0]];summary=summarize(rows,outdir)
    write_csv(outdir/'all_repeats.csv',rows)
    (outdir/'checks.json').write_text(json.dumps([p[3] for p in parts],indent=2)+'\n')
    if a.stage=='smoke':
        sources=[r for r in summary if r['source']!='ALL'];overall=next(r for r in summary if r['source']=='ALL')
        gate={'continue':all(r['workflow_pp']>0 for r in sources) and overall['workflow_pp']>=1,'criterion':'two source means positive and equal-source gain >=1 P@25 percentage point','equal_source_gain_pp':overall['workflow_pp'],'not_a_confirmatory_test':True}
        (outdir/'gate.json').write_text(json.dumps(gate,indent=2)+'\n');print(json.dumps(gate),flush=True)
    else:
        print(json.dumps([r for r in summary if r['source']=='ALL']),flush=True)

if __name__=='__main__':main()
