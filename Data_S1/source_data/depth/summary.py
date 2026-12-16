"""Summarize paired scores, check additive identities and verify 40% pilot controls."""
import numpy as np, pandas as pd, sys
from pathlib import Path
root=Path(sys.argv[1])
d=root/'channels_full'
s1=Path(__file__).resolve().parents[2]
df=pd.read_csv(d/'inputs.csv')
keys=['panel','source','repeat']
groups=pd.read_csv(d/'groups.csv')
shuffled=pd.read_csv(root/'shuffle/paired_inputs.csv').set_index(keys)
assert len(shuffled)==384 and not shuffled.index.has_duplicates
robust=[]
pil=pd.read_csv(s1/'source_data/decision_study/profile/results/allocations.csv')
rows=[]
for p in ['P1','P2']:
    for k in ['pp','SD']:
        z=df[df.panel==p].pivot(index=keys,columns='arm',values=k)

        mm=pil[pil.panel==p].pivot(index=keys,columns='allocation',values='p25' if k=='pp' else 'response')*(100 if k=='pp' else 1)
        for a,b in [('II','wI'),('MM','wM')]:
            assert (z[a]-mm[b]).abs().max()<1e-9
        for a,b in [('FF','EE'),('euclidF','euclidE'),('rawF','rawE'),('pilotF','pilotE'),('virtualWFF','virtualWEE'),('pilotWF','pilotWE'),('FE','EE'),('EF','EE'),('FF','EF'),('FF','FE'),('MI','II'),('IM','II'),('MM','II'),('MM','MI'),('MM','IM')]:
            z[a+'-'+b]=z[a]-z[b]
        z['X_weight']=z['FF-EE']-z['rawF-rawE']
        z['X_geometry']=z['FF-EE']-z['euclidF-euclidE']
        z['X_depth']=z['FF-EE']-z['FE-EE']-z['EF-EE']
        z['X_denom']=z['MM-II']-z['IM-II']-z['MI-II']
        sub=groups[groups.panel==p].pivot(index=keys,columns=['score','group'],values='delta_'+k)
        for sc,key in [('raw','rawF-rawE'),('geometry','FF-EE'),('euclid','euclidF-euclidE')]:
            assert np.max(abs(sub[sc].sum(1)-z[key]))<1e-9
        arm = z['FF-EE'] - shuffled.loc[z.index,'CF_minus_shuffle_'+k]
        assert len(arm)==len(z) and arm.notna().all()
        X=pd.DataFrame({'weighted':z['FF-EE'], 'fixed_pilot_weight':z['pilotWF-pilotWE'],
                        'shuffled':arm, 'weighted_minus_shuffled':z['FF-EE']-arm})
        # Four screens with the same number of paired pilot inputs within panel.
        R=X.to_numpy().reshape(4,-1,len(X.columns))
        nr=R.shape[1]
        ids=np.random.default_rng(2026121537).integers(nr,size=(4,10000,nr))
        boot=sum(R[i,ids[i]].mean(axis=1)/4 for i in range(4))
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,c in enumerate(X.columns):
            robust.append(dict(panel=p,metric=k,contrast=c,avg=X[c].mean(),lo=lo[j],hi=hi[j], **X[c].groupby('source').mean().to_dict()))
        m=z.groupby('source').mean()
        x=z.to_numpy().reshape(4,-1,len(z.columns));nr=x.shape[1]
        ids=np.random.default_rng(2026121537).integers(nr,size=(4,10000,nr))
        arr=sum(x[i,ids[i]].mean(axis=1)/4 for i in range(4))
        lo,hi=np.quantile(arr,[.025,.975],axis=0)
        for j,c in enumerate(z.columns):
            rows.append(dict(panel=p,metric=k,contrast=c,avg=m[c].mean(),lo=lo[j],hi=hi[j],**m[c].to_dict()))
o=pd.DataFrame(rows)
o.to_csv(root/'summary.csv',index=False)
pd.DataFrame(robust).to_csv(root/'sensitivity.csv',index=False)
groups_mean = pd.read_csv(d/'groups_mean.csv')
groups_mean.to_csv(root/'groups_mean.csv',index=False)
