"""Audit Figures 1–5 against retained scientific display inputs.

Usage: python audit_main.py FIGURE_DIR AUDIT_OUTPUT_DIR
This validates source hashes, scientific arithmetic, displayed values, and vector files.
It does not fit a model, resample observations, or run new experiments.
"""
from pathlib import Path
import sys, json, hashlib, re
import numpy as np
import pandas as pd
import fitz

HERE=Path(__file__).resolve().parent
DATA=HERE/'source_data'
FIGURES=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve();OUT.mkdir(parents=True,exist_ok=True)
manifest=json.loads((HERE/'main_input_sha256.json').read_text())
for name,sha in manifest.items():
    actual=hashlib.sha256((DATA/name).read_bytes()).hexdigest()
    assert actual==sha, ('Frozen source changed',name)
records=[];checks=[]
def add(fig,panel,item,value,lo=None,hi=None,unit='',source='',level=''):
    if lo is not None:assert lo<=value<=hi,(fig,panel,item)
    records.append(dict(figure=fig,panel=panel,item=item,estimate=float(value),lower=lo,upper=hi,unit=unit,conditional_interval=level,source=source))
def equal(a,b,label,tol=1e-11):
    assert abs(float(a)-float(b))<tol,(label,a,b)
    checks.append(label)
def read(name,**kw):return pd.read_csv(DATA/name,**kw)
def signed(x,n=3):return f'{x:+.{n}f}'.replace('-','−')
def assert_text(fig,value):
    assert value in texts[fig],('Missing displayed value',fig,value)

texts={}
vector=[]
for i in range(1,6):
    f=FIGURES/f'Figure_{i}.pdf';d=fitz.open(f);page=d[0]
    assert len(d)==1 and abs(page.rect.width-504)<.01,(i,page.rect)
    assert len(page.get_images())==0, ('Raster plot in PDF',i)
    texts[i]=page.get_text()
    assert 'PertRank' not in texts[i],('Historical method label',i)
    ss=[s['size'] for b in page.get_text('dict')['blocks'] if 'lines'in b for l in b['lines'] for s in l['spans']]
    vector.append({'figure':i,'width_pt':page.rect.width,'height_pt':page.rect.height,'minimum_font_pt':min(ss),'median_font_pt':float(np.median(ss)),'embedded_raster_images':len(page.get_images())})
    assert (FIGURES/f'Figure_{i}.svg').is_file()
    assert (FIGURES/f'Figure_{i}.png').is_file()

# Figure 1A: two existing D3 contrasts, with distinct fixed components.
a=read('figures_shared/Figure_1A_contrasts.csv').set_index('contrast')
assert len(a)==2
assert set(a.source)=={'D3'} and set(a.reference)=={'same-screen'}
assert set(a.target_cells)=={20} and set(a.K)=={25}
refit=pd.read_csv(HERE/'supp_1_5_data/figS1_refit.csv')
raw_geometry=refit[(refit.panel=='Responsive')&(refit.contrast=='PertRank − Euclidean')].iloc[0]['original']
attenuation=pd.read_csv(HERE/'supp_1_5_data/design_attenuation.csv')
compression_cost=attenuation[attenuation.setting=='E4 D3 responsive 20'].iloc[0]['fixed_weight_coordinate_cost']
equal(a.loc['G_minus_E','delta_P_at_K'],raw_geometry,'F1A D3 geometry at fixed original readout')
equal(a.loc['compressed_minus_original','delta_P_at_K'],-compression_cost,'F1A D3 compression at fixed geometry weights')
assert a.loc['G_minus_E','fixed_component']=='original readout'
assert a.loc['compressed_minus_original','fixed_component']=='geometry weights'
for contrast,row in a.iterrows():
    equal(row.delta_pp,100*row.delta_P_at_K,'F1A unit conversion '+contrast)
    add(1,'A',contrast,row.delta_pp,unit='percentage points',source='figures_shared/Figure_1A_contrasts.csv')
    assert_text(1,signed(row.delta_pp,2))
for label in ['Original readout fixed','Geometry weights fixed','same-screen P@25 change (pp)']:
    assert_text(1,label)

# Figure 1B–D: sixteen control-loading ratios and eight matched contrasts.
a=read('figures_shared/Figure_1B_loadings.csv',index_col=0)
for gene_set,row in a.iterrows():
    for key,value in row.items():
        add(1,'B',gene_set+' / '+key,value,unit='fold over all weighting genes',source='figures_shared/Figure_1B_loadings.csv')
        assert_text(1,f'{value:.1f}×')
a=read('figures_shared/Figure_1CD_precision.csv')
assert len(a)==8
for r in a.itertuples():
    add(1,'C' if r.source=='D4' else 'D',r.source+' / '+r.contrast,r.delta_pp,r.lo,r.hi,'percentage points','figures_shared/Figure_1CD_precision.csv','pointwise 95%')
    assert_text(1,signed(r.delta_pp))
for source in a.source.unique():
    q=a[a.source==source].set_index('contrast')
    equal(q.loc['G-E','delta_pp']-q.loc['PC12-E','delta_pp'],q.loc['G-PC12','delta_pp'],'F1 nested axis contrast '+source)

# Figure 2: native workflow comparisons and matched components.
b=read('estimator_figure/values.csv').fillna('')
assert len(b)==42
for r in b.itertuples():
    factor=1 if r.panel=='B' else 100
    lo=None if r.lower95=='' else float(r.lower95)*factor
    hi=None if r.upper95=='' else float(r.upper95)*factor
    value=float(r.estimate)*factor
    add(2,r.panel,r.item+' / '+r.comparison_or_input,value,lo,hi,'P@25' if r.panel=='B' else 'percentage points','estimator_figure/values.csv','paired conditional 95%' if lo is not None else '')
    if not r.comparison_or_input.startswith('Input '):assert_text(2,f'{value:.3f}' if r.panel=='B' else signed(value))
for state in ('Rest','Stimulated'):
    q=b[(b.panel=='A')&(b['item']==state)]
    equal(q[q.comparison_or_input.str.startswith('Input ')].estimate.astype(float).mean(),q[q.comparison_or_input==''].estimate.iloc[0],'F2 five-input mean '+state)
q=b[b.panel=='B'].set_index('item').estimate.astype(float)
equal(q['PertRank']-q['Euclidean'],b[(b.panel=='A')&(b['item']=='Original')].estimate.iloc[0],'F2 raw geometry mean equals G-E')

# Figure 3: fixed GBP1 effects, four-arm ranks, response accounting and 1,742 lists.
c=read('figures_shared/Figure_3ABC_candidates.csv').set_index(['target','arm'])
assert len(c)==16
targets=['STAT1','IRF9','EGR3','ZNF217']
for target in targets:
    sub=c.loc[target]
    assert sub.raw_effect.nunique()==sub.reference_effect.nunique()==sub.reference_rank.nunique()==1
    for arm in ['E','PC12']:
        v=c.loc[(target,arm),'weight'];add(3,'A',target+' / '+arm+' weight',v,unit='weight',source='figures_shared/Figure_3ABC_candidates.csv');assert_text(3,f'{v:.4f}')
    for column in ['energy_share','noise_share']:
        add(3,'A',target+' / PC12 '+column,c.loc[(target,'PC12'),column],unit='fraction',source='figures_shared/Figure_3ABC_candidates.csv')
    v=c.loc[(target,'E'),'raw_effect'];add(3,'A',target+' shallow effect',v,unit='retained gene-effect units',source='figures_shared/Figure_3ABC_candidates.csv');assert_text(3,signed(v))
    for arm in ['E','PC12','PC345','G']:
        add(3,'B',target+' / '+arm+' rank',c.loc[(target,arm),'rank'],unit='rank',source='figures_shared/Figure_3ABC_candidates.csv')
    v=c.loc[(target,'E'),'reference_effect'];add(3,'C',target+' reference effect',v,unit='log2(CPM+1)',source='figures_shared/Figure_3ABC_candidates.csv');assert_text(3,signed(v))
    add(3,'C',target+' reference rank',c.loc[(target,'E'),'reference_rank'],unit='rank',source='figures_shared/Figure_3ABC_candidates.csv')
for arm in ['E','PC12','PC345','G']:
    add(3,'B',arm+' list hits',c.loc[(targets[0],arm),'list_hits'],unit='hits per ten',source='figures_shared/Figure_3ABC_candidates.csv')
gain=sum(c.loc[(t,'E'),'reference_effect']*(int(c.loc[(t,'E'),'rank']<=10)-int(c.loc[(t,'G'),'rank']<=10))/10 for t in targets)
add(3,'C summary','whole-list directed gain',gain,unit='log2(CPM+1)',source='figures_shared/Figure_3ABC_candidates.csv');assert_text(3,signed(gain,4))
equal(gain,0.09136491242173174,'F3 directed whole-list response')
cc=read('figures_shared/Figure_3D_counts.csv').set_index('source')
pool=cc.loc['pooled_counts']
assert sum(pool[x] for x in ['gain','loss','turnover_same_precision','no_turnover'])==1742
for key in ['gain','loss','turnover_same_precision','no_turnover']:
    add(3,'D',key,pool[key],unit='lists',source='figures_shared/Figure_3D_counts.csv');assert_text(3,str(int(pool[key])))
    equal(cc.drop('pooled_counts')[key].sum(),pool[key],'F3 pooled list category '+key)

# Figure 4: six arms, 24 forest estimates, all direction splits and all exchanges.
d=pd.read_csv(FIGURES/'Figure_4_SourceData.csv')
assert len(d)==50
for r in d.itertuples():
    lo=None if pd.isna(r.lower) else r.lower;hi=None if pd.isna(r.upper) else r.upper
    add(4,r.panel,r.item,r.estimate,lo,hi,r.unit,r.source,'pointwise conditional 95%' if lo is not None else '')
    if r.panel=='A':assert_text(4,f'{r.estimate:.5f}')
    if r.panel=='D':assert_text(4,signed(r.estimate,4))
    if r.panel=='E':assert_text(4,f'{r.estimate:.2f}' if 'places' in r.item else signed(r.estimate,4))
all_lists=read('mechanism/results/all_lists.csv')
d3=read('programs/d3_tables/interaction/program_interactions.csv').set_index('program')
external=json.loads((DATA/'programs/external_summary.json').read_text())['contrasts']
for screen,panel in [('D3','B'),('sci-Plex3','C')]:
    for program in d3.index:
        for readout in ['raw','ASH']:
            row=d[(d.panel==panel)&(d['item']==program+' / '+readout)].iloc[0]
            expected=all_lists[(all_lists.benchmark==screen)&(all_lists.program==program)&(all_lists.readout==readout)].G_minus_E.mean()
            equal(row.estimate,expected,'F4 fixed readout mean '+screen+' / '+program+' / '+readout)
            if screen=='D3':
                ref=d3.loc[program];key=readout.lower();lo,hi=ref[key+'_ci_low'],ref[key+'_ci_high']
            else:
                ref=external['geometry_on_'+readout+'_readout']['utility']['by_program'][program];lo,hi=ref['conditional_interval'];assert ref['conditional_interval_level']==.95
            equal(row.lower,lo,'F4 lower interval '+screen+' / '+program+' / '+readout)
            equal(row.upper,hi,'F4 upper interval '+screen+' / '+program+' / '+readout)
weights=read('programs/external_method_scores.csv').set_index('arm')
for r in read('decision_study/checks/results/readout_swaps.csv').itertuples():
    equal(r.mean_replaced_slots/10*r.pooled_in_minus_out,r.delta_utility_G_minus_E,'F4 replacement identity '+r.task+' '+r.readout)
    if r.task=='sci-Plex3':equal(weights.loc[r.readout+'_wM','utility']-weights.loc[r.readout+'_w0','utility'],r.delta_utility_G_minus_E,'F4 arm-to-exchange consistency '+r.readout)
assert weights.utility.idxmax()=='ash_w0'
q=read('mechanism/results/swaps_by_program.csv')
q=q[(q.benchmark=='sci-Plex3')&(q.program=='HALLMARK_INTERFERON_GAMMA_RESPONSE')&(q.readout=='raw')&(q.direction=='pooled')].iloc[0]
equal(q.per_list/10*(q.in_mean-q.out_mean),q.G_minus_E,'F4 IFN-gamma example accounting')
assert q.mass==24 and q.lists==12

# Figure 5: 26 exact paired contrasts; retain special family-adjusted intervals.
e=pd.read_csv(FIGURES/'Figure_5_SourceData.csv')
assert len(e)==26
profile=read('decision_study/profile/results/paired.csv')
allocation=read('decision_study/allocation/results/contrasts.csv')
depth=read('depth/reference/eight_settings.csv')
sensitivity=read('depth/reference/sensitivity.csv')
for r in e.itertuples():
    if r.panel_letter=='A':
        if r.contrast=='BA-wM':
            ref=allocation[(allocation.panel==r.query_panel)&(allocation.width==50)&(allocation.arm=='Reliability')].iloc[0]
            expected=(ref.delta_pp,ref.family_low_pp,ref.family_high_pp)
            assert r.conditional_interval=='Bonferroni family 95%'
        else:
            ref=profile[(profile.panel==r.query_panel)&(profile.metric=='p25')&(profile.contrast==r.contrast)].iloc[0];expected=(ref.point,ref.lo,ref.hi)
    elif r.panel_letter in ['B','C']:
        ref=depth[(depth.panel==r.query_panel)&(depth.B==30)&(depth.width==45)&(depth.contrast==r.contrast)].iloc[0];expected=(ref['mean'],ref.lo,ref.hi)
    else:
        ref=sensitivity[(sensitivity.panel==r.query_panel)&(sensitivity.metric=='pp')&(sensitivity.contrast==r.contrast)].iloc[0];expected=(ref.avg,ref.lo,ref.hi)
    for name,actual,target in zip(['estimate','lower','upper'],[r.estimate,r.low,r.high],expected):equal(actual,target,'F5 '+r.query_panel+' '+r.contrast+' '+name)
    add(5,r.panel_letter,r.query_panel+' / '+r.contrast,r.estimate,r.low,r.high,r.unit,'depth and decision_study retained tables',r.conditional_interval)
    if r.panel_letter in ['A','D']:assert_text(5,signed(r.estimate))

frame=pd.DataFrame(records)
frame.to_csv(OUT/'Main_Figures_Values_Audited.csv',index=False)
source=pd.DataFrame([{'relative_input':n,'sha256':s,'bytes':(DATA/n).stat().st_size} for n,s in manifest.items()])
source.to_csv(OUT/'Main_Figures_Input_Manifest.csv',index=False)
summary={'status':'PASS','frozen_input_files':len(manifest),'display_data_records':len(frame),'numerical_fields':int(frame[['estimate','lower','upper']].count().sum()),'arithmetic_and_interval_checks':len(checks),'checks':checks,'vector_files':vector,'scope':'Figure values, uncertainty intervals, unit labels, accounting identities, source hashes and vector export. No model fitting or new biological inference.'}
(OUT/'Main_Figures_Audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ['checks','vector_files']},indent=2))
