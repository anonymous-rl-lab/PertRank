#!/usr/bin/env python3
"""Validate the S6–S10 figures against the immutable v45 input tables.

This checks figure inputs, selected numerical objects, PDF geometry and complete
screen/panel labels. It does not fit models or rerun the underlying experiments.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import pandas as pd
import fitz

HERE=Path(__file__).resolve().parent

def read(path):return pd.read_csv(path,float_precision='round_trip')

def main(out):
    data=HERE/'source_data'
    manifest=json.loads((HERE/'supp_6_10_manifest.json').read_text())
    for r in manifest:
        assert hashlib.sha256((HERE/r['path']).read_bytes()).hexdigest()==r['sha256'],r['path']
    counts={}
    # S6: recorded values and interval endpoints are the archived values.
    frame=read(out/'S6_plot_values.csv')
    actual={(r['panel'],r['label']):(r['estimate'],r['lower'],r['upper']) for r in frame.to_dict('records')}
    def exact(panel,label,x,low=np.nan,high=np.nan):
        np.testing.assert_array_equal(actual[panel,label],(x,low,high))
    curve=read(data/'figures/d4_raw_depth_curve.csv')
    d=json.loads((data/'figures/figure_values.json').read_text())['d4_depth']
    for row in curve.to_dict('records'):exact('A',f"unweighted_{row['input_cells']}_cells",row['P25'])
    for name in ('Euclidean','PertRank'):
        row=d['methods'][name];low,high=[v['value'] for v in row['conditional_inverse_95_endpoints']]
        exact('A',name+'_equivalent_cells',row['n_equivalent'],low,high)
        exact('A',name+'_20cell_precision',row['target_score'])
        np.testing.assert_allclose(row['target_score'],np.interp(row['n_equivalent'],curve.input_cells,curve.P25),rtol=1e-12)
    v=d['paired_metric_equivalent_depth_difference']
    low,high=[r['value'] for r in v['conservative_conditional_inverse_95_envelope']]
    exact('A','paired_equivalent_depth_difference',v['point'],low,high)
    dep=read(data/'figures/depth_interaction.csv').set_index('contrast')
    for k in ('n20','n50','n100'):
        r=dep.loc[k];exact('B',k,r.point,r.lower_95,r.upper_95)
    q=read(data/'application/CTLA4_summary.csv').set_index('direction')
    for side in ('up','down'):
        for method in ('Euclidean_P25','PertRank_P25'):exact('C',side+'_'+method,q.loc[side,method])
    for label,n in [('candidates',561),('input_cells',20),('shortlist_size',25)]:exact('D',label,n)
    tr=read(data/'figures/panel_transfer.csv');tr=tr[tr.units=='delta_P25'].set_index('quantity')
    for key in ('raw','Euclidean','PR_M'):
        v=tr.loc['PertRank-'+key];exact('E',key,v.point,v.lower_95,v.upper_95)
    counts['S6_numeric_objects']=len(frame)
    # S7/S8: preserve the original pointwise paired intervals and pp conversion.
    a=read(out/'S7_S8_plot_values.csv');b=read(data/'fixed_target/PertRank_FixedTarget_SourceData.csv')
    for fig,kind in [('S7','main'),('S8','source_detail')]:
        for panel in 'ABCD':
            x=a[(a.figure==fig)&(a.panel==panel)]
            y=b[(b.figure==kind)&(b.figure_panel==panel.lower())&b.plotted]
            np.testing.assert_array_equal(x[['estimate','lower','upper']].to_numpy(),y[['mean','low','high']].to_numpy())
    counts['S7_S8_interval_triplets']=len(a)
    # S9: use paired endpoints as supplied, never sum subgroup CI bounds.
    a=read(out/'S9_plot_values.csv');b=read(data/'fixed_seats/reversal.csv')
    expected=set(map(tuple,b[['mean_pp','lower95_pp','upper95_pp']].to_numpy()))
    assert len(a)==42
    assert all(tuple(r) in expected for r in a[['estimate','lower','upper']].to_numpy())
    counts['S9_interval_triplets']=len(a)
    # S10: four random-recovery contrasts and exact-quota reference points.
    a=read(out/'S10_plot_values.csv');b=read(data/'v35/capture/full/summary.csv').query("source=='ALL'").set_index('panel')
    rr=read(data/'v35/capture/full/all_repeats.csv')
    for x in a.to_dict('records'):
        r=b.loc[x['panel']];m=x['metric']
        np.testing.assert_array_equal([x['estimate'],x['lower'],x['upper']],[r[m],r[m+'_lower95'],r[m+'_upper95']])
        if m=='workflow_pp':base=r.ideal_workflow_pp
        else:
            sub=rr[rr.panel==x['panel']];base=np.mean(100*(sub.ideal_GG_p25-sub.ideal_EE_p25))
        np.testing.assert_allclose(x['exact_quota'],base,rtol=1e-14,atol=1e-14)
    counts['S10_interval_triplets']=len(a)
    figures=[]
    for n in range(6,11):
        doc=fitz.open(out/f'Supplementary_Figure_{n}.pdf');p=doc[0]
        text=p.get_text()
        assert not p.get_images() and len(doc)==1 and abs(p.rect.width-504)<.1
        assert 'PertRank' not in text
        if n==8:
            assert text.count('Panel 1')==2 and text.count('Panel 2')==2,text
            assert 'Panel 1   |   BA' in text and 'Panel 1   |   CF' in text
            assert 'Panel 2   |   BA' in text and 'Panel 2   |   CF' in text
        spans=[s for b in p.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
        font_min=min(s['size'] for s in spans)
        assert font_min>=7.99,(n,font_min)
        figures.append(dict(figure=f'S{n}',width_pt=p.rect.width,height_pt=p.rect.height,min_font_pt=font_min,embedded_image_count=0))
    receipt=dict(status='PASS',immutable_input_files=len(manifest),**counts,figures=figures)
    (out/'S6_S10_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out-dir',type=Path,required=True)
    main(ap.parse_args().out_dir.resolve())
