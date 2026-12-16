"""Descriptive secondary accounting on archived summaries and moments; no refit."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd


def membership(y,mask,k=10):
    s=np.where(mask,-np.inf,y)
    cut=np.sort(s,axis=1)[:,[-k]]
    above=s>cut
    tie=s==cut
    prob=above+tie*((k-above.sum(axis=1,keepdims=True))/tie.sum(axis=1,keepdims=True))
    np.testing.assert_allclose(prob.sum(axis=1),k)
    assert not prob[mask].any()
    return prob

def external(root,out):
    b=root/'v35/biology'
    q=pd.read_csv(b/'all_query_direction_effects.csv')
    q['du']=q.response_U_G-q.response_U_E
    x=q.delta_P10.round(10)
    print('P10 wins, ties, losses, gain >=.20, membership changes',sum(x>0),sum(x==0),sum(x<0),sum(x>=.2),sum(q.moved>0))
    omissions=[]
    print('all vs omit GBP1 (source means)')
    for sub in (q,q.loc[q.query_symbol!='GBP1']):
        omissions.append(sub.groupby('source')[['delta_P10','du']].mean().mean().to_dict())
    pd.DataFrame(omissions,index=['all','omit_GBP1_both_directions']).rename_axis('analysis').to_csv(out/'omit_GBP1.csv')
    dest=b/'inputs'
    def read(name):
        with np.load(dest/(name+'.npz'),allow_pickle=True) as z:return {k:z[k] for k in z.files}
    ref=read('query_reference')
    ryi={t:i for i,t in enumerate(ref['query_ids'])}
    rxi={t:i for i,t in enumerate(ref['target_symbols'])}
    sources=['D1','D2','D3']
    dat={s:read(s+'_predictions_locked') for s in sources}
    candidates=sorted(set().union(*(set(d['target_symbols']) for d in dat.values())))
    records=[]
    for drop in [None]+candidates:
        row={'omitted':drop or 'BASELINE'}
        for s,d in dat.items():
            cols=d['target_symbols']
            assert len(set(cols))==len(cols)
            mask=d['own_mask'].astype(bool)|(cols==drop)[None,:]
            truth=ref['mean_effect'][np.ix_([ryi[y] for y in d['query_ids']],[rxi[c] for c in cols])]
            preds=[]
            for weight in ('w0y','W1'):
                y=d['raw_effect']*d[weight][None,:]
                preds.append(np.vstack([membership(direction*y,mask) for direction in (1,-1)]))
            if drop is None:np.testing.assert_allclose(preds,d['top10_probability'][1:])
            pref=np.vstack([membership(direction*truth,mask) for direction in (1,-1)])
            delta=((preds[1]-preds[0])*pref).sum(axis=1)/10
            if drop is None:np.testing.assert_allclose(delta,q.loc[q.source==s,'delta_P10'],atol=1e-13)
            row[s]=delta.mean()
        row['equal_source_delta_P10']=np.mean([row[s] for s in sources])
        records.append(row)
    res=pd.DataFrame(records)
    res.to_csv(out/'drop_one_candidate.csv',index=False)
    print('candidate count',len(candidates))
    print(res.iloc[1:].agg({s:['min','max'] for s in res.columns[1:]}))
    print(res.nsmallest(3,'equal_source_delta_P10'))
    print(res.nlargest(3,'equal_source_delta_P10'))


root,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
def save(d,name): d.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def load(f):return pd.read_csv(root/f)
external(root,out)
d=load('programs/d3_tables/interaction/program_interactions.csv')
t=load('programs/d3_tables/fixed/contrasts.csv').set_index('contrast')
s=load('programs/external_replacement_summary.csv').set_index('contrast')
u=load('programs/overall_contrasts.csv').query("metric=='utility'").set_index('contrast')
rows=[]; diffs=[]
for task in ['D3','sci-Plex3']:
    for readout in ['raw','ash']:
        if task=='D3':
            m=d[readout+'_replacements'].mean()
            gain=d[readout+'_geometry'].mean()
            np.testing.assert_allclose(gain,t.loc['original_geometry' if readout=='raw' else 'ASH_geometry','delta_utility'])
        else:
            key='geometry_on_'+('raw' if readout=='raw' else 'ASH')+'_readout'
            rec=s.loc[key]
            m,gain=rec.mean_replacement_mass,rec.mean_utility_difference
            np.testing.assert_allclose(gain,u.loc[key,'estimate'])
            np.testing.assert_allclose(10*gain/m,rec.mass_weighted_entering_reference_mean-rec.mass_weighted_leaving_reference_mean)
        rows.append(dict(task=task,readout=readout,mean_replaced_slots=m,pooled_in_minus_out=10*gain/m,delta_utility_G_minus_E=gain))
    x,y=rows[-2:]
    m0,m1=x['mean_replaced_slots'],y['mean_replaced_slots']
    h0,h1=x['pooled_in_minus_out'],y['pooled_in_minus_out']
    a,b=(m1-m0)*(h1+h0)/20,(m1+m0)*(h1-h0)/20
    key='readout_by_geometry_interaction'
    expected=t.loc[key,'delta_utility'] if task=='D3' else u.loc[key,'estimate']
    np.testing.assert_allclose(a+b,expected)
    diffs.append(dict(task=task,interaction=expected,mass_term=a,quality_term=b))
save(pd.DataFrame(rows),'readout_swaps')
save(pd.DataFrame(diffs),'symmetric_accounting')
f=load('fixed_seats/fixed_seats_repeats.csv')
r=f.groupby(['panel','source','group','contrast']).delta_pp.mean().groupby(['panel','group','contrast']).mean().unstack()
r['interaction_pp']=r['GG-EG']-r['GE-EE']
for panel,h in r.groupby(level=0):
    h=h.droplevel(0)
    np.testing.assert_allclose(h.loc['same'],h.loc['same_added']+h.loc['same_pilot'])
    np.testing.assert_allclose(h.loc['all'],h.loc['same']+h.loc['more']+h.loc['less'])
save(r.reset_index(),'allocation_contributions_pp')
cap=load('v35/capture/full/all_repeats.csv')
c=cap.groupby(['panel','source']).mean(numeric_only=True).reset_index()
c['workflow_pp']=100*(c.recovery_GG_p25-c.recovery_UniformG_p25)
c['geometry_pp']=100*(c.recovery_GG_p25-c.recovery_EE_p25)
a=c[['panel','source','workflow_pp','geometry_pp']]
save(pd.concat([a]+[a[a.source!=v].groupby('panel').mean(numeric_only=True).reset_index().assign(source='omit_'+v) for v in list(a.source.unique())+['none']]),'recovery_pp')
q=root/'v35/biology/inputs'
z=np.load(q/'D1_shallow_cells.npz',allow_pickle=False)
proj=z['projected'].mean(1)**2
E=z['gram'].mean((1,2))
bio=pd.DataFrame(dict(target=z['target_symbols'],PC1_fraction_total=proj[:,0]/E,PC1_fraction_top5=proj[:,0]/proj.sum(1)))
save(bio,'D1_PC1')
names=json.loads((q/'tcell_gene_symbols.json').read_text())['symbols']
w=pd.DataFrame(dict(symbol=[names.get(i) for i in z['query_ids']],absolute_loading=abs(z['U_query'][:,0])))
w['rank_in_289']=w.absolute_loading.rank(ascending=False,method='min')
save(w.sort_values('rank_in_289'),'D1_query_loadings')
print('PASS: paired membership and additive accounting')
