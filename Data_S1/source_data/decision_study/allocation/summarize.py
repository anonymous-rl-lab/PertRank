"""Paired bootstrap conditional on fixed sources, panels, references and cell pools."""
import numpy as np
import pandas as pd
from pathlib import Path

def summarize(data,out):
    rng=np.random.default_rng(2026121536)
    scores=[];contrasts=[];widths=[]; sources=[]
    for panel,p in data.groupby('panel'):
        draws=[]
        for src,z in p.groupby('source'):
            mat=z.pivot(index='repeat',columns=['width','arm'],values='p25').sort_index(axis=1)
            assert len(mat)==(32 if panel=='P1' else 64) and mat.shape[1]==24 and not mat.isna().any().any()
            n=len(mat)
            w=rng.multinomial(n,np.ones(n)/n,size=10000)
            draws.append(np.vstack((mat.mean().values,w@mat.values/n)))
            for (q,a),v in mat.mean().items():
                sources.append(dict(panel=panel,source=src,width=q,arm=a,mean_p25=v,delta_pp=100*(mat[q,'BA'].mean()-v)))
        v=np.mean(draws,axis=0)
        by=dict(zip(mat.columns,v.T))
        for (q,a),val in by.items():
            lo,hi=np.quantile(val[1:],[.025,.975])
            key=dict(panel=panel,width=q,arm=a)
            scores.append(dict(**key,mean_p25=val[0],low=lo,high=hi))
            if a=='BA':continue
            diff=100*(by[q,'BA']-val)
            lo,hi=np.quantile(diff[1:],[.025,.975])
            adj=np.quantile(diff[1:],[.025/6,1-.025/6]) if q==50 and a in ['Reliability','No-position','No-proximity'] else [None,None]
            contrasts.append(dict(**key,delta_pp=diff[0],low_pp=lo,high_pp=hi,slots_per25=diff[0]/4,
                                  family_low_pp=adj[0],family_high_pp=adj[1]))
            for other in (5,50):
                if q>=other:continue
                y=diff-100*(by[other,'BA']-by[other,a])
                l,h=np.quantile(y[1:],[.025,.975])
                widths.append(dict(**key,minus_width=other,difference_pp=y[0],low_pp=l,high_pp=h))
    for name,items in [('scores',scores),('contrasts',contrasts),('by_source',sources),('width_effects',widths)]:
        pd.DataFrame(items).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    data.groupby(['panel','width','arm'])[['overlap_with_BA','tied_recipient_cutoff']].mean().dropna().reset_index().to_csv(out/'recipients.csv',index=False,float_format='%.12g')

if __name__=='__main__':
    import sys
    dest=Path(sys.argv[1])
    summarize(pd.read_csv(dest/'inputs.csv'),dest)

