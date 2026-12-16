"""Aggregate the eight fixed depth settings into a pointwise interval table."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
d=Path(sys.argv[1])
a=pd.read_csv(d/'budgets/paired.csv')
cols=['panel','B','width','source','repeat','raw_pp','raw_SD','euc_pp','euc_SD','delta_pp','delta_SD']
a['panel']='P1'
c=pd.read_csv(d/'channels_full/inputs.csv')
z=c.pivot(index=['panel','source','repeat'],columns='arm',values=['pp','SD'])
t=pd.DataFrame(index=z.index)
for met in ['pp','SD']:
    for k,x,y in [('raw','rawF','rawE'),('euc','euclidF','euclidE'),('delta','FF','EE')]:
        t[k+'_'+met]=z[met,x]-z[met,y]
t['B']=30;t['width']=45
g=pd.concat([a[cols],t.reset_index()[cols]],ignore_index=True)
g['scoring_pp']=g.delta_pp-g.raw_pp;g['scoring_SD']=g.delta_SD-g.raw_SD
g['geometry_pp']=g.delta_pp-g.euc_pp;g['geometry_SD']=g.delta_SD-g.euc_SD
r=[]
for (panel,B,width),s in g.groupby(['panel','B','width']):
    s=s.sort_values(['source','repeat'])
    names=list(s.columns)[5:]
    x=s[names].to_numpy().reshape(4,-1,len(names))
    idx=np.random.default_rng(2026121537).integers(x.shape[1],size=(4,10000,x.shape[1]))
    xx=np.stack([v[j].mean(1) for v,j in zip(x,idx)]).mean(0)
    lo,hi=np.quantile(xx,[.025,.975],axis=0)
    for j,k in enumerate(names):
        y=x[:,:,j].mean(1)
        r.append(dict(panel=panel,B=B,width=width,contrast=k,mean=y.mean(),lo=lo[j],hi=hi[j],omit_min=((y.sum()-y)/3).min(),omit_max=((y.sum()-y)/3).max(),**dict(zip(sorted(s.source.unique()),y))))
z=pd.DataFrame(r);z.to_csv(d/'eight_settings.csv',index=False)
for k,x in z.groupby('contrast'):
    print(k, x['mean'].min(),x['mean'].max(),x.omit_min.min(),x.omit_max.max(),(x.iloc[:,-4:].to_numpy()>0).sum())
