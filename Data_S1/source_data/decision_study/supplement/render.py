"""Render vector Figures S2 and S6–S8 from the supplied estimates and intervals.

Run with: python decision_study/supplement/render.py --out-dir OUTPUT
No native fitting, external data or network access is needed.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Use the exact drawing conventions and physical point units of the main figures.
spec = importlib.util.spec_from_file_location(
    "decision_figures", ROOT / "decision_study/figures/render.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
INK, SUB, TEAL, NAVY, VIOLET = g.INK, g.SUB, g.TEAL, g.NAVY, g.VIOLET
ORANGE, EDGE, GREY, PALE = g.ORANGE, g.EDGE, g.GREY, g.PALE
text, rule, num = g.text, g.rule, g.number
read = g.read


def band(ax, y, letter, heading, x=1, right=503):
    g.shade(ax, x, right, y, 19, PALE)
    text(ax, x+4, y, letter, 12, INK, True)
    text(ax, x+20, y, heading, 10, INK, True)


def interval(ax, x, y, lo, hi, decimals=3):
    label = f'[{num(lo,decimals,False)}, {num(hi,decimals,False)}]'
    text(ax, x, y, label, 9, SUB, ha='right')


def field(ax, top, rows, axis, ticks, step=16, x1=149, x2=348, digits=3, td=1):
    """One scale per stated contrast group. Endpoints cannot be clipped."""
    y1, y2 = top - step/2, top + step*(len(rows)-.5)
    scale = g.forest(ax, x1, x2, y1, y2, axis, ticks, td, ticksize=8.3)
    for j, (label, estimate, lower, upper, color, emph) in enumerate(rows):
        y = top + j*step
        if emph:
            g.shade(ax, 1, 503, y, step-.3, g.AQUA)
        text(ax, 5, y, label, 9, INK, emph)
        g.whisker(ax, scale, y, estimate, lower, upper, color,
                  'D' if emph else 'o', 5.7)
        text(ax, 402, y, num(estimate, digits), 9.2, color, True, 'right')
        interval(ax, 499, y, lower, upper, digits)


def headings(ax, y, metric):
    text(ax, 403, y, metric, 8.7, NAVY, True, 'right')
    text(ax, 499, y, '95% interval', 8.7, NAVY, True, 'right')


def plot_s7():
    df = read('fixed_target/PertRank_FixedTarget_SourceData.csv')
    df = df[(df.figure=='main') & df.plotted]
    assert (df.K==25).all() and (df.B_bar==30).all() and (df.B1==10).all()
    assert np.allclose(df['mean'], 100*df.raw_mean)
    ax = g.canvas(456)
    labels = {
        'a': ['GE − EE    E scoring', 'GG − EG    G scoring',
              'GG − EE    Both stages', 'Interaction'],
        'b': ['Panel 1    BA', 'Panel 1    CF', 'Panel 2    BA', 'Panel 2    CF'],
        'c': ['RPE1','K562','Jurkat','HepG2','Equal-source mean','Without RPE1'],
        'd': ['GE − EE    Revised rule', 'GG    Revised − original']
    }
    heights = [11, 124, 237, 383]
    titles = ['Original BA: allocation and scoring on panel 1',
              'Original BA and CF: total geometry gain (GG − EE)',
              'Revised BA: GE − EE by source on panel 2',
              'Revised BA: two required gains on panel 2']
    for k, y, name in zip('abcd', heights, titles):
        rec = df[df.figure_panel==k]
        assert len(rec)==len(labels[k])
        if k=='a':
            assert list(rec.contrast)==['allocation_at_E','allocation_at_G',
                                        'total_geometry','interaction']
        if k=='b':
            assert list(zip(rec.target_panel,rec.policy))==[
                ('initial50','BA'),('initial50','CF'),('new50','BA'),('new50','CF')]
        if k=='c':
            assert list(rec.label)==labels[k]
        if k=='d':
            assert list(rec.contrast_type)==['within_rule','paired_same_method_change']
        band(ax, y, k, name)
        headings(ax,y,'ΔP@25 (pp)')
        rows=[]
        for i, (lab,r) in enumerate(zip(labels[k],rec.to_dict('records'))):
            col = TEAL if r['target_panel']=='initial50' else VIOLET
            if (k=='a' and i==0) or (k=='d' and i==1):
                col = ORANGE
            rows.append((lab,r['mean'],r['low'],r['high'],col,k=='c' and i==4))
        if k=='d':
            field(ax,y+23,rows,(-.1001,.1501),[-.10,-.05,0,.05,.1,.15],step=18,td=2)
        else:
            field(ax,y+23,rows,(-.135,.466),[-.1,0,.1,.2,.3,.4],step=16.5)
    return ax


def plot_s8():
    df = read('fixed_target/PertRank_FixedTarget_SourceData.csv')
    df = df[(df.figure=='source_detail') & df.plotted]
    assert (df.contrast=='total_geometry').all() and (df.K==25).all()
    np.testing.assert_allclose(df['mean'], 100*df.raw_mean)
    ax = g.canvas(457)
    for idx, k in enumerate('abcd'):
        rec=df[df.figure_panel==k]
        assert list(rec.label)==['RPE1','K562','Jurkat','HepG2','Equal-source mean']
        assert (rec.target_panel==('initial50' if idx<2 else 'new50')).all()
        np.testing.assert_allclose(rec['mean'].iloc[:4].mean(), rec['mean'].iloc[4])
        lab = 'BA' if idx%2==0 else 'CF'
        assert (rec.policy==lab).all()
        y=11+114*idx
        band(ax,y,k,f'Panel {1+idx//2}    {lab}    |    GG − EE')
        headings(ax,y,'ΔP@25 (pp)')
        rows=[(r['label'],r['mean'],r['low'],r['high'],
               TEAL if idx<2 else VIOLET, i==4)
              for i,r in enumerate(rec.to_dict('records'))]
        field(ax,y+20,rows,(-.265,1.07),[-.25,0,.25,.50,.75,1],step=14,x1=125,td=2)
    return ax


def plot_s2():
    base = ROOT/'v35/native_baselines'
    mix = json.loads((base/'mixscale_sensitivity/RESULTS.json').read_text(encoding='utf8'))
    rv = json.loads((base/'rvalues_comparison/SUMMARY.json').read_text(encoding='utf8'))
    assert not rv['pending_tasks']
    ax=g.canvas(462)
    band(ax,11,'a','D3    |    P@25 by Mixscale output and comparison method')
    variants=['Mixscale_beta_weight','Mixscale_native_signed_z','Mixscale_native_log2FC']
    short=['Coefficient','Signed z','Log₂ fold change']
    x=g.forest(ax,156,423,24,112,(0,.35),[0,.05,.1,.15,.2,.25,.3,.35],2,ticksize=8.4)
    for i,key in enumerate(['Unweighted','Euclidean','PertRank']+variants):
        val=mix['means'][key]
        lab=key if i<3 else 'Mixscale: '+short[i-3].lower()
        c=[GREY,NAVY,TEAL][i] if i<3 else VIOLET
        y=31+14.65*i
        text(ax,6,y,lab,9,INK,i==2)
        g.shade(ax,x(0),x(val),y,8,c,z=2)
        text(ax,497,y,num(val,4,False),9.3,c,True,'right')
    band(ax,145,'b','PertRank − Mixscale')
    headings(ax,145,'ΔP@25')
    rows=[]
    for key,lab in zip(variants,short):
        v=mix['comparisons']['PertRank - '+key]
        rows.append((lab,v['diff'],*v['conditional_ci95'],VIOLET,False))
    field(ax,168,rows,(-.005,.303),[0,.1,.2,.3],step=16,x1=148,x2=340,digits=4)
    band(ax,241,'c','P@K on common queries with both rvalues priors')
    tasks=['D4_Rest','D4_Stim8hr','External_D3_Rest','External_D1_Rest','External_D2_Rest']
    labels=['D4 rest','D4 stimulated','D3 external RNA','D1 external RNA','D2 external RNA']
    methods=['raw','Euclidean','PertRank','rvalues_conjugate','rvalues_nonparametric']
    cols=[103,163,229,285,343,406,496]
    titles=['K','Queries','Unweighted','Euclidean','PertRank','Conjugate','Nonparametric']
    for xx, name in zip([5]+cols,['Task']+titles):
        text(ax,xx,264,name,8.6,NAVY,True, 'left' if xx==5 else 'right')
    rule(ax,4,272,500,272)
    rows=[]
    for i,(t,name) in enumerate(zip(tasks,labels)):
        v=rv['tasks'][t]
        cov=v['coverage']
        query=f"{cov['evaluated_queries']}/{cov['original_queries']}"
        y=282+14.5*i
        if i%2: g.shade(ax,2,502,y,14.5,'#F5F8FA')
        text(ax,5,y,name,8.9)
        for col,(xx,cell) in enumerate(zip(cols,[25 if i<2 else 10,query]+
                [num(v['means'][m],4,False) for m in methods])):
            text(ax,xx,y,str(cell),9,TEAL if col==4 else INK,col==4,'right')
        cmp=v['comparisons']['PertRank - rvalues_nonparametric']
        np.testing.assert_allclose(v['means']['PertRank']-v['means']['rvalues_nonparametric'],
                                   cmp['difference_P_at_K'])
        rows.append((name,cmp['difference_P_at_K'],*cmp['conditional_ci95'],TEAL,False))
    band(ax,362,'d','PertRank − nonparametric rvalues')
    headings(ax,362,'ΔP@K')
    field(ax,382,rows,(-.002,.10),[0,.02,.04,.06,.08,.10],step=14.7,
          x1=120,x2=339,digits=4,td=2)
    return ax

def plot_s6():
    ax=g.canvas(448)
    curve=read('figures/d4_raw_depth_curve.csv')
    depth=json.loads((ROOT/'figures/figure_values.json').read_text(encoding='utf8'))['d4_depth']
    diff=read('figures/depth_interaction.csv').set_index('contrast')
    query=read('application/CTLA4_summary.csv').set_index('direction')
    tr=read('figures/panel_transfer.csv')
    tr=tr[tr.units=='delta_P25'].set_index('quantity')
    band(ax,11,'a','D4 resting cells: unweighted input needed to match 20-cell weighted precision')
    for y, l, t, t2 in [(171,'b','D3: performance by depth','D4 stimulated: CTLA4 ranking'),
                        (320,'d','From screen to shortlist','D3 rest panel in stimulated D4')]:
        band(ax,y,l,t,1,247)
        band(ax,y,chr(ord(l)+1),t2,257,503)
    # The left plot and right table use the same two interpolated crossings.
    np.testing.assert_allclose(depth['raw_curve'], curve.P25)
    xcell = lambda n: 36 + (n-20)*6.45
    yprecision = lambda v: 120 - (v-.29)*728
    for v in [.30,.35,.40]:
        rule(ax,xcell(20),yprecision(v),xcell(50),yprecision(v))
        text(ax,29,yprecision(v),num(v,2,False),8.5,SUB,ha='right')
    text(ax,4,32,'P@25',8.7,NAVY,True)
    rule(ax,xcell(20),120,xcell(50),120,GREY)
    for n in curve.input_cells:
        text(ax,xcell(n),130,str(n),8.5,SUB,ha='center')
    ax.plot([xcell(n) for n in curve.input_cells],[yprecision(v) for v in curve.P25],
            color=GREY,marker='o',lw=1.4,ms=4,zorder=3)
    for y,name in [(69,'Euclidean'),(91,'PertRank')]:
        row = depth['methods'][name]
        n,v = row['n_equivalent'],row['target_score']
        np.testing.assert_allclose(v,np.interp(n,curve.input_cells,curve.P25))
        color,shape = (NAVY,'s') if name=='Euclidean' else (TEAL,'D')
        ax.plot([xcell(20),xcell(n),xcell(n)],[yprecision(v),yprecision(v),120],
                ls='--',lw=1.15,color=color)
        g.marker(ax,xcell(n),yprecision(v),color,shape,6.4)
        g.marker(ax,260,y,color,shape,6.4)
        text(ax,271,y,name,9.2,INK)
        text(ax,403,y,num(n,2,False),9.5,color,True,'right')
        lo,hi = [end['value'] for end in row['conditional_inverse_95_endpoints']]
        interval(ax,499,y,lo,hi,2)
    text(ax,134,147,'Unweighted cells per candidate',9,SUB,ha='center')
    text(ax,256,45,'20-cell method',9,NAVY,True)
    text(ax,403,45,'Cells',9,NAVY,True,'right')
    text(ax,499,45,'95% interval',9,NAVY,True,'right')
    rule(ax,256,56,500,56)
    rule(ax,256,104,500,104)
    delta = depth['paired_metric_equivalent_depth_difference']
    diff_bounds = [end['value'] for end in delta['conservative_conditional_inverse_95_envelope']]
    text(ax,256,117,'Paired difference',9.1,INK,True)
    text(ax,403,117,num(delta['point'],2),9.5,TEAL,True,'right')
    interval(ax,499,117,*diff_bounds,decimals=2)
    # b: paired change by depth
    text(ax,4,194,'Ranking cells per candidate',9,SUB)
    scale=g.forest(ax,60,189,206,274,(-.022,.032),[-.02,0,.02],2,ticksize=8.5)
    for i,label in enumerate(['20','50','100']):
        y=217+23*i
        v=diff.loc['n'+label]
        text(ax,4,y,label+' cells',9,INK)
        g.whisker(ax,scale,y,v.point,v.lower_95,v.upper_95,TEAL,size=5.7)
        text(ax,243,y,num(v.point,4),9,TEAL,True,'right')
    text(ax,122,300,'PertRank − ASH, ΔP@25',8.9,SUB,ha='center')
    # c: CTLA4 expected precision for two directions
    text(ax,262,194,'P@25',9,SUB)
    for x,lab,col in [(319,'Euclidean',NAVY),(407,'PertRank',TEAL)]:
        g.shade(ax,x,x+10,194,7,col,z=2)
        text(ax,x+14,194,lab,8.5,col,True)
    x=g.forest(ax,312,447,206,274,(0,.7),[0,.2,.4,.6],1,ticksize=8.5)
    for i,side in enumerate(['up','down']):
        y=222+36*i
        text(ax,262,y,side.capitalize(),9,INK,True)
        for off,key,col in [(-7,'Euclidean_P25',NAVY),(7,'PertRank_P25',TEAL)]:
            v=query.loc[side,key]
            g.shade(ax,x(0),x(v),y+off,9,col,z=2)
            text(ax,493,y+off,num(v,2,False),9,col,True,'right')
    text(ax,382,300,'First fixed input',8.9,SUB,ha='center')
    # d: the reference is attached only after ranking.
    assert (query.candidates==561).all()
    stages=[('Input','561 candidates, 20 cells each'),
            ('Query','CTLA4 increase or decrease'),
            ('Select','25 by weighted effect'),
            ('Inspect','Effects, weights, annotations'),
            ('Evaluate','Reference support')]
    for i,(label,detail) in enumerate(stages):
        y=347+22*i
        if i==2: g.shade(ax,1,247,y,21,g.AQUA)
        else: rule(ax,4,y+10.5,246,y+10.5)
        text(ax,5,y,label,9,TEAL if i==2 else NAVY,True)
        text(ax,65,y,detail,9.1)
    # e: transfer across state and donor
    text(ax,262,347,'PertRank minus comparator, ΔP@25',9,SUB)
    x=g.forest(ax,335,447,359,430,(0,.1),[0,.05,.1],2,ticksize=8.5)
    for i,(comparator,lab,c) in enumerate([('raw','Unweighted',GREY),
                                            ('Euclidean','Euclidean',NAVY),
                                            ('PR_M','Pearson',TEAL)]):
        v=tr.loc['PertRank-'+comparator]
        y=371+23*i
        text(ax,262,y,lab,9,INK)
        g.whisker(ax,x,y,v.point,v.lower_95,v.upper_95,c,size=5.5)
        text(ax,501,y,num(v.point,4),8.8,c,True,'right')
    return ax


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,required=True)
    out=ap.parse_args().out_dir
    out.mkdir(exist_ok=True,parents=True)
    for n,draw in [(2,plot_s2),(6,plot_s6),(7,plot_s7),(8,plot_s8)]:
        fig=draw().figure
        dest=out/f'Supplementary_Figure_{n}.pdf'
        fig.savefig(dest,metadata={'CreationDate':None,'ModDate':None})
        g.plt.close(fig)
        print(dest.name)

