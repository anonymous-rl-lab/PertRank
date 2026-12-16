"""Post hoc P1 replay only. python -B budget.py ../code/Data_S2 new_dir
Data_S1 (sibling of Data_S2) supplies the archived paired checks, not predictions.
E and F denote even and fractional additions, both with G priorities and G scoring.
The 35% E and 45% F arms are the original low-budget BA and CF respectively.
"""
import os, sys, runpy, tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode = True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import pandas as pd
from pertrank_decisions.engine import fixed_target_engine as e
D, OUT = (Path(x).resolve() for x in sys.argv[1:])
sys.path.insert(0, str(D/'analysis'))
from assignment import fixed_scores, SOURCES

def predict(p, B, rep):
    cfg = e.RunConfig(B_bar=B)
    n, pool, _ = p.readouts.shape
    pilot, cap = cfg.pilot_depth, pool-cfg.pilot_depth
    L = n*(B-pilot)
    seed = 2026+50000+100*B+rep
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(pool) for _ in range(n)])
    beta, _ = e.calibrate_pilot_beta(p,order[:,:pilot],cfg)
    stats = e.stats_from_subsets(p,order[:,:pilot])
    w = e.compute_pertrank_weights(stats,p,beta)
    bref = min(round(L/max(round(.35*n),30)),cap)
    u = e.compute_boundary_acquisition(stats,w,p,bref,25,.5)
    scores = {'U':fixed_scores(e,p,order[:,:B],beta)}
    info = []
    for width in (35,40,45):
        m = round((width/100)*n)
        assert 30 <= m and m*8 <= L <= m*cap
        E = e.balanced_active_allocation(u,L,m,cap,p.candidate_ids)
        F = e.capped_fractional_allocation(u,L,cap,p.candidate_ids,width/100,8)
        assert np.array_equal(E>0,F>0)
        for tag, inc in [('E',E),('F',F)]:
            assert inc.sum()==L and inc.min()>=0 and inc.max()<=cap and (inc>0).sum()==m
            subsets = [o[:pilot+x] for o,x in zip(order,inc)]
            ms=e.stats_from_subsets(p,subsets)
            scores[tag+str(width)] = ms.readout_mean*e.compute_pertrank_weights(ms,p,beta)[:,None]
            scores['raw'+tag+str(width)] = ms.readout_mean
            scores['euc'+tag+str(width)] = ms.readout_mean*e.compute_pertrank_weights(ms,p,0.)[:,None]
        info.append(dict(B=B,pilot=pilot,repeat=rep,seed=seed,beta=beta,width=width,n=n,
                         m=m,cap=cap,L=L,spare=m*cap-L,fill=L/(m*cap),
                         fraction_capped=np.sum(F==cap)/m,sd_F=np.std(F[F>0]),
                         moved_share=np.abs(E-F).sum()/(2*L)))
    return scores, info

def run(job):
    root, src = job
    c = root/'caches'/src
    p = e.online_from_npz(c/'genes_online.npz')
    p.validate(25)
    ref, rows = None, []
    for B in (20,25):
        for rep in range(32):
            scores, info = predict(p,B,rep)
            if ref is None:
                ref = e.reference_from_npz(c/'genes_reference.npz')
                assert (ref.query_ids,ref.candidate_ids)==(p.query_ids,p.candidate_ids)
                truth = e.bidirectional_memberships(ref.readouts,25,p.eligibility)
                y = np.stack((ref.readouts.T,-ref.readouts.T),axis=1)/np.sqrt(p.ctrl_variance[:,None,None])
            values = {}
            for k,s in scores.items():
                hit = e.bidirectional_memberships(s,25,p.eligibility)
                values[k] = np.array([np.mean(np.sum(hit*x,axis=2)/25) for x in (truth,y)])
            for row in info:
                a = str(row['width'])
                for tag in ('E','F','U'):
                    row[tag+'_p25'],row[tag+'_SD'] = values[tag+a if tag!='U' else tag]
                delta = values['F'+a]-values['E'+a]
                dr=values['rawF'+a]-values['rawE'+a]; de=values['eucF'+a]-values['eucE'+a]
                rows.append(dict(source=src,**row,delta_pp=100*delta[0],delta_SD=delta[1],raw_pp=100*dr[0],raw_SD=dr[1],euc_pp=100*de[0],euc_SD=de[1],interaction_pp=100*(delta[0]-dr[0]),interaction_SD=delta[1]-dr[1]))
        print(src,B,'done',flush=True)
    return rows

def verify(df):
    file = D.parent/'Data_S1/source_data/fixed_target/independent_results_audit/paired_contrasts.csv'
    old = pd.read_csv(file).query("target_type=='genes' and K==25 and B_bar in [20,25] and contrast=='adaptive_vs_uniform_G'")
    checks = []
    for w,tag,policy in [(35,'E','BA'),(45,'F','CF')]:
        f = df[df.width==w]
        for m,metric in [('p25','p_at_k'),('SD','response_utility')]:
            z = old[(old.policy==policy)&(old.metric==metric)]
            a = f.merge(z,left_on=['source','B','pilot','repeat'],right_on=['dataset','B_bar','B1','repeat'],validate='one_to_one')
            err = abs(a[tag+'_'+m]-a['U_'+m]-a.value)
            assert len(a)==len(z)==len(f)==256 and np.all(err<1e-12)
            checks.append(dict(policy=policy,metric=metric,comparisons=len(err),max_abs_error=err.max()))
    return pd.DataFrame(checks)

def summarize(df):
    rows = []
    names = ['fill','fraction_capped','sd_F','moved_share','raw_pp','raw_SD','euc_pp','euc_SD','interaction_pp','interaction_SD','delta_pp','delta_SD']
    for (B,width),s in df.groupby(['B','width']):
        raw = s.sort_values(['source','repeat'])[names].to_numpy().reshape(4,32,-1)
        idx = np.random.default_rng(2026121537).integers(32,size=(4,10000,32))
        draws = np.stack([x[i].mean(axis=1) for x,i in zip(raw,idx)])
        for j,src in enumerate(sorted(SOURCES)+['ALL']):
            v = raw.mean(axis=0) if src=='ALL' else raw[j]
            boot = draws.mean(axis=0) if src=='ALL' else draws[j]
            lo,hi = np.quantile(boot,[.025,.975],axis=0)
            rows.append(dict(panel='P1',B=B,width=width,source=src,**dict(zip(names,v.mean(axis=0))),
                             low_pp=lo[-2],high_pp=hi[-2],low_SD=lo[-1],high_SD=hi[-1]))
    return pd.DataFrame(rows)

if __name__=='__main__':
    assert __debug__ and not OUT.exists() and D not in OUT.parents and D!=OUT
    OUT.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as t:
        root = Path(t)
        runpy.run_path(str(D/'run.py'))['restore'](root)
        with ProcessPoolExecutor(int(os.environ.get('PERTRANK_DEPTH_WORKERS', '2'))) as pool:
            df = pd.DataFrame([r for part in pool.map(run,[(root,x) for x in SOURCES]) for r in part])
    verify(df).to_csv(OUT/'checks.csv',index=False)
    df.to_csv(OUT/'paired.csv',index=False)
    table = summarize(df)
    table.to_csv(OUT/'summary.csv',index=False)
    print(table[table.source=='ALL'].round(5).to_string(index=False))
