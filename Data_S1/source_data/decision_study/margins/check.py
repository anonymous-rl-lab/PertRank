"""Finite-list margin and reference checks on all external RNA tasks.
Usage: python -B check.py SOURCE_DATA OUTPUT. No fitting or reference-based tuning.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

K=10
def top(s):
    c=np.sort(s)[-K]
    return (s>c).astype(float)+(s==c)*((K-(s>c).sum())/(s==c).sum())

def evaluate(src,out):
    b=src/'v35/biology'
    p=b/'inputs'
    with np.load(p/'query_reference.npz',allow_pickle=False) as z:
        ref=pd.DataFrame(z['mean_effect'],index=z['query_ids'],columns=z['target_symbols'])
    records=[]
    example=[]
    for source in ('D1','D2','D3'):
        with np.load(p/(source+'_predictions_locked.npz'),allow_pickle=False) as z:
            q=z['query_ids']
            names=z['target_symbols']
            valid=~z['own_mask']
            e=z['raw_effect']*z['w0y'][None,:]
            g=z['raw_effect']*z['W1'][None,:]
            mat=ref.loc[q,names].to_numpy()
            archived=z['top10_probability']
        for h,(direct,d) in enumerate([('increase',1),('decrease',-1)]):
            for row,gene in enumerate(q):
                ok=valid[row]
                x,y,u=[d*m[row,ok] for m in (e,g,mat)]
                a,v,t=map(top,(x,y,u))
                for k,vec in enumerate([a,v],1):
                    np.testing.assert_allclose(vec,archived[k,h*len(q)+row,ok],atol=1e-13,rtol=0)
                step=y-x
                diff=v-a
                enter=diff>0
                exit_=diff<0
                moved=diff[enter].sum()
                assert abs(moved+diff[exit_].sum())<1e-12
                old=np.sort(x)
                gap=old[-K]-old[-K-1]
                swing=np.ptp(step)
                # Strict old boundary: an outside score catching any old insider
                # under the new rule is necessary and sufficient for a change.
                reach=np.nan
                if gap>0:
                    reach=y[a==0].max()-y[a==1].min()
                    assert (reach>=0)==(moved>0)
                if gap>swing:
                    assert moved==0
                # Check the pair inequalities directly, including ties.
                if moved>0:
                    assert x[enter].max()<=x[exit_].min()
                    assert y[enter].min()>=y[exit_].max()
                    for value in (u,t):
                        gain=diff@value/K
                        exchanged=(diff[enter]@value[enter])/moved-(-diff[exit_]@value[exit_])/moved
                        assert abs(gain-moved*exchanged/K)<1e-12
                if source=='D1' and gene=='ENSG00000117228' and d==-1:
                    for i in np.flatnonzero(enter):
                        for j in np.flatnonzero(exit_):
                            example.append(dict(entrant=names[ok][i],displaced=names[ok][j],
                                old_gap=x[j]-x[i],entrant_shift=step[i],displaced_shift=step[j],
                                relative_shift=step[i]-step[j],new_lead=y[i]-y[j],
                                entrant_alone_would_pass=y[i]>x[j],displaced_alone_would_pass=x[i]>y[j]))
                records.append(dict(source=source,query_id=gene,direction=direct,
                        old_gap=gap,shift_range=swing,crossing_margin=reach,moved=moved,
                        delta_P10=diff@t/K,delta_response=diff@u/K))
    out.mkdir(parents=True,exist_ok=True)
    r=pd.DataFrame(records)
    keys=['source','query_id','direction']
    orig=pd.read_csv(b/'all_query_direction_effects.csv').set_index(keys)
    cur=r.set_index(keys)
    assert len(cur)==len(orig) and cur.index.is_unique and orig.index.is_unique
    old=orig.loc[cur.index]
    np.testing.assert_allclose(old[['moved','delta_P10']],cur[['moved','delta_P10']],atol=1e-12)
    np.testing.assert_allclose(old.response_U_G-old.response_U_E,cur.delta_response,atol=1e-12)
    # Round-off when a change is exactly zero is not counted as a directional win.
    rows=[]
    for label,s in list(r.groupby('source'))+[('pooled_counts',r)]:
        nz=s.moved>0
        same=s.delta_P10.abs()<1e-12
        rows.append(dict(source=label,lists=len(s),initial_cutoff_ties=(s.old_gap==0).sum(),
              stable_by_range_bound=(s.old_gap>s.shift_range).sum(),no_turnover=(~nz).sum(),
              turnover=nz.sum(),turnover_same_precision=(nz&same).sum(),
              gain=(s.delta_P10>1e-12).sum(),loss=(s.delta_P10< -1e-12).sum()))
    for file,tab in [('direction_checks',r),('counts',pd.DataFrame(rows)),('GBP1_crossings',pd.DataFrame(example))]:
        tab.to_csv(out/(file+'.csv'),index=False,float_format='%.12g',lineterminator='\n')

if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))

