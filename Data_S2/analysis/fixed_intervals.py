"""Reproduce archived Monte Carlo streams and decompose each paired bootstrap contrast."""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base.parent/'scientific/full/PertRank_Fixed_Target_20261211'
out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else base
SEED=2026121101
DRAWS=10000
data=pd.read_csv(out/'fixed_seats_repeats.csv')
groups=['more','less','same','all','more_new','more_extra','less_lost','less_extra','same_added','same_pilot']
ct={'allocation_at_E':'GE-EE','allocation_at_G':'GG-EG','interaction':'interaction'}
saved=[];errors=[]
def record(pid,ds,kind,point,B,tgt):
    assert np.max(abs(B[:,:3].sum(axis=1)-B[:,3]))<1e-11
    limits=np.quantile(B,[.025,.975],axis=0)
    expected=[tgt.mean_percentage_points,tgt.ci95_low_percentage_points,tgt.ci95_high_percentage_points]
    calc=[point[3],limits[0,3],limits[1,3]]
    err=np.max(abs(np.asarray(expected)-np.asarray(calc)))
    assert err<1e-10,(pid,ds,kind,calc,expected)
    errors.append(err)
    for j,g in enumerate(groups):
        saved.append(dict(panel=pid,source=ds,contrast=kind,group=g,mean_pp=point[j],lower95_pp=limits[0,j],
                          upper95_pp=limits[1,j],bootstrap_draws=DRAWS,seed=SEED))
for pid,folder in [('P1','independent_results_audit'),('P2','new_target_validation/original/audit')]:
    rng=np.random.default_rng(SEED)
    order=pd.read_csv(root/folder/'paired_by_source_bootstrap.csv')
    totals=pd.read_csv(root/folder/'paired_equal_source_bootstrap.csv')
    pooled={k:[] for k in ct}
    # The original audit_factorial.analyze_rows enumerated rows in exactly this file order.
    # Every call, including programs and other policies/budgets, advances the RNG.
    for r in order.itertuples(index=False):
        n=int(r.n_repeats)
        ix=rng.integers(0,n,size=(DRAWS,n))
        if (r.target_type,r.B_bar,r.policy,r.metric)!=('genes',30,'BA','p_at_k') or r.contrast not in ct:
            continue
        kind=ct[r.contrast]
        d=data[(data.panel==pid)&(data.source==r.dataset)]
        def vec(contrast):
            return d[d.contrast==contrast].pivot(index='repeat',columns='group',values='delta_pp').loc[range(n),groups].to_numpy()
        v=vec('GG-EG')-vec('GE-EE') if kind=='interaction' else vec(kind)
        # Common index per contrast across all groups and the two paired allocation arms.
        # For interaction the difference of four matched arm scores is formed before resampling.
        boot=v[ix].mean(axis=1)
        point=v.mean(axis=0)
        record(pid,r.dataset,kind,point,boot,r)
        pooled[r.contrast].append((point,boot))
    for contrast,entries in pooled.items():
        assert len(entries)==4
        src=totals[(totals.target_type=='genes')&(totals.B_bar==30)&(totals.policy=='BA')&
                   (totals.metric=='p_at_k')&(totals.contrast==contrast)]
        assert len(src)==1
        point=np.mean([x[0] for x in entries],axis=0)
        B=np.mean([x[1] for x in entries],axis=0)
        record(pid,'ALL',ct[contrast],point,B,src.iloc[0])
tab=pd.DataFrame(saved)
tab.to_csv(out/'fixed_seats_ci.csv',index=False,float_format='%.12g')
summary=tab[(tab.source=='ALL')&tab.group.isin(groups[:4])]
summary.to_csv(out/'fixed_seats_ci_overview.csv',index=False,float_format='%.12g')
print(summary.round(7).to_string(index=False))
print('Checks against archived total estimates and bounds:',len(errors),'max error (pp):',max(errors))
