"""Independent numerical checks: python independent.py RESTORED_ROOT RESULTS/inputs.csv
Uses no archived Python code. Supply restored Data S2 inputs and allocation output tables.
Default: one noninitial repeat per panel and source, all groups, all eight policies;
summaries use every input. Run with a normal (non-optimized) Python interpreter.
"""
from pathlib import Path
import sys, json, hashlib, math
import numpy as np
import pandas as pd
from scipy.special import erfc

K = 25
SOURCES = ['RPE1', 'K562_essential', 'Jurkat', 'HepG2']
PANELS = [('P1','caches','baseline_confirmation',32),
          ('P2','validation_caches','new_target_validation/original',64)]

def sha(a):
    return hashlib.sha256(str(a.shape).encode()+a.dtype.str.encode()+a.tobytes()).hexdigest()

def memberships(scores,eligible):
    """Scores and eligibility have matching candidate x gene shapes."""
    nom = []
    for s in (scores, -scores):
        border = np.sort(np.where(eligible,s,-np.inf),axis=0)[-K]
        above, equal = s>border, s==border
        above &= eligible
        equal &= eligible
        prob = above + equal * ((K-above.sum(0))/equal.sum(0))
        np.testing.assert_allclose(prob.sum(0),K,atol=1e-12)
        nom.append(prob)
    return np.stack(nom)

def check_input(root, pi, si, rep, allrows):
    panel,cache,records,_=PANELS[pi]
    src=SOURCES[si]
    rows=allrows.loc[(panel,src,rep)].sort_index()
    c=root/cache/src
    par=json.loads((root/records/(src+'__genes__b30')/'calibration.json').read_text())[rep]
    beta=par['beta']
    assert (rows.beta==beta).all()
    with np.load(c/'genes_online.npz',allow_pickle=False) as d:
        y,p=d['eff_q'],d['proj']
        n,capacity,q=y.shape
        gene,ids,eligible=d['query_gene_names'],d['pert_names'],d['eligibility']
        ctrl=d['ctrl_q_var']/d['n_ctrl_onl']
        adj=(d['trC']-beta*d['lam_hat'].sum())/d['n_ctrl_onl']
        g=np.zeros((n,capacity,capacity))
        i,j=np.triu_indices(capacity,1)
        g[:,i,j]=g[:,j,i]=d['gram_offdiag']
        g[:,np.arange(capacity),np.arange(capacity)]=d['gram_diag']
    rng=np.random.default_rng(par['seed'])
    order=np.vstack([rng.permutation(capacity) for _ in ids])
    assert sha(order)==par['sample_hash']
    # Individual profiles, no use of the production engine or fast lookup table.
    # Apply the directional projection to the Gram matrix before taking moments.
    def updated(j,b):
        xi=order[j,:b]
        proj=p[j,xi]
        h=g[j][np.ix_(xi,xi)]-beta*proj@proj.T
        obs=h.mean()
        noise=(np.trace(h)/b-obs)/(b-1)+adj
        return (np.clip(1-noise/obs,0,1) if obs>0 else 0)*y[j,xi].mean(0)
    from functools import lru_cache
    score=lru_cache(None)(updated)
    pilot=y[np.arange(n)[:,None],order[:,:10]]
    effects=pilot.mean(1)
    var=pilot.var(1,ddof=1)
    # Calculate pilot reliability separately, using the projected Gram matrix.
    weights=[]
    for j,idx in enumerate(order[:,:10]):
        h=g[j][np.ix_(idx,idx)]-beta*p[j,idx]@p[j,idx].T
        e=h.mean()
        weights.append(max(0,min(1,1-((h.trace()/10-e)/9+adj)/e)) if e>0 else 0)
    weights=np.array(weights)
    m=max(30,round(.4*n))
    base,rem=divmod(n*20,m)
    avg=min(round(n*20/m),capacity-10)
    def allocate(cols):
        include=eligible[:,cols].any(1)
        gate=.25+.75*weights
        priorities={'Reliability':weights}
        effect=np.zeros(n); reduction=np.zeros(n)
        one_side=np.zeros(n); full=np.zeros(n)
        for i in cols:
            ok=eligible[:,i]
            e=effects[:,i]
            effect+=abs(e)*ok
            se=np.maximum(1e-10,var[:,i]/10+ctrl[i])**.5
            D=(se-np.maximum(1e-10,var[:,i]/(10+avg)+ctrl[i])**.5)*ok
            reduction+=D
            side=[]; ba=[]
            for s in [weights*e,-weights*e]:
                mid=np.mean(np.sort(s[ok])[-K-1:-K+1])
                z=(s-mid)/(np.maximum(.08,weights)*se)
                half=.25*erfc(-z/math.sqrt(2))
                side.append(half)
                ba.append(half+.5*erfc(abs(z)/math.sqrt(2)))
            one_side+=D*np.maximum(*side)
            full+=D*np.maximum(*ba)
        priorities.update({'Magnitude':effect,'Uncertainty':reduction,'No-position':gate*reduction,
                           'No-proximity':gate*one_side,'BA':gate*full})
        depth={}
        for a,u in priorities.items():
            ranking=sorted(np.flatnonzero(include),key=lambda j:(-u[j],ids[j]))
            depth[a]=np.zeros(n,dtype=np.int64)
            depth[a][ranking[:m]]=base
            depth[a][ranking[:rem]]+=1
        return depth
    preds={}
    for width in [50,5,1]:
        ix=list(range(q))
        if width==5:ix.sort(key=lambda i:hashlib.sha256(('PR36|'+gene[i]).encode()).digest())
        for group in range(0,q,width):
            cols=ix[group:group+width]
            increments=allocate(cols)
            if width==50:original=increments['BA']
            for arm,a in increments.items():
                key=(width,arm)
                if key not in preds:preds[key]=[[],np.empty((n,q))]
                preds[key][0].append(a)
                for j,num in enumerate(a):
                    preds[key][1][j,cols]=score(j,num+10)[cols]
    # Open reference only after all targeted priorities and predictions are fixed.
    with np.load(c/'genes_reference.npz',allow_pickle=False) as d:
        assert np.array_equal(d['pert_names'],ids) and np.array_equal(d['query_gene_names'],gene)
        pref=memberships(d['ref_q'],eligible)
    def p25(s):
        return float((memberships(s,eligible)*pref).sum(1).mean()/K)
    errors=[]
    for key,(allocations,pred) in preds.items():
        assert sha(np.stack(allocations))==rows.loc[key,'allocation_hash'],(panel,src,rep,key)
        errors.append(abs(p25(pred)-rows.loc[key,'p25']))
    rng=np.random.default_rng(np.random.SeedSequence([2026121201,pi,si,rep]))
    shuffled=np.stack([rng.permutation(original) for _ in range(128)])
    assert sha(shuffled)==rows.loc[(50,'Random'),'allocation_hash']
    random=np.mean([p25(np.stack([score(j,k+10) for j,k in enumerate(a)])) for a in shuffled])
    uniform=p25(np.stack([score(j,30) for j in range(n)]))
    for width in [1,5,50]:
        errors.extend([abs(uniform-rows.loc[(width,'Uniform'),'p25']),abs(random-rows.loc[(width,'Random'),'p25'])])
    print(panel,src,rep,'24 scores, max error',max(errors),flush=True)
    assert max(errors)<1e-12
    return max(errors)

def check_aggregation(data,results):
    ref=pd.read_csv(results/'scores.csv')
    estimates=pd.read_csv(results/'contrasts.csv')
    by_source=pd.read_csv(results/'by_source.csv')
    widths=pd.read_csv(results/'width_effects.csv')
    assert len(ref)==48 and len(estimates)==42 and len(by_source)==192 and len(widths)==42
    assert len(data)==9216 and len(data.drop_duplicates(['panel','source','width','repeat','arm']))==9216
    errors=[]
    for r in ref.itertuples():
        sel=data[(data.panel==r.panel)&(data.width==r.width)&(data.arm==r.arm)]
        per=sel.groupby('source').p25.mean()
        assert len(per)==4 and len(sel)==(128 if r.panel=='P1' else 256)
        errors.append(abs(np.mean(per)-r.mean_p25))
    s=data.pivot(index=['panel','source','repeat','width'],columns='arm',values='p25')
    assert s.shape==(1152,8) and not s.isna().any().any()
    for r in by_source.itertuples():
        v=s.loc[(r.panel,r.source)].xs(r.width,level='width')
        errors.extend([abs(r.mean_p25-v[r.arm].mean()),abs(r.delta_pp-100*(v.BA-v[r.arm]).mean())])
    for r in estimates.itertuples():
        t=s.loc[r.panel].xs(r.width,level='width')
        net=(t.BA-t[r.arm]).groupby('source').mean().mean()
        errors.extend([abs(100*net-r.delta_pp),abs(25*net-r.slots_per25)])
    for r in widths.itertuples():
        v=s.loc[r.panel]
        delta=(v.BA-v[r.arm]).unstack()
        diff=(delta[r.width]-delta[r.minus_width]).groupby('source').mean().mean()
        errors.append(abs(100*diff-r.difference_pp))
    print('All 384 inputs, group means, contrasts and width differences, max rounding error',max(errors),flush=True)
    assert max(errors)<1e-10

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use Python -O for this verification.')
    root,inputs=map(Path,sys.argv[1:])
    raw=pd.read_csv(inputs)
    check_aggregation(raw,inputs.parent)
    data=raw.set_index(['panel','source','repeat','width','arm']).sort_index()
    errors=[check_input(root,i,j,PANELS[i][3]-1,data) for i in range(2) for j in range(4)]
    print('Verified 8 independent reconstructions; maximum absolute P@25 discrepancy:',max(errors))
