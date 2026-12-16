"""Render vector Figures S6–S8 from the supplied estimates and intervals.

Run with: python decision_study/supplement/render.py --out-dir OUTPUT
No native fitting, external data or network access is needed.
"""
import argparse
import importlib.util
import json
import hashlib
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Use the exact drawing conventions and physical point units of the main figures.
spec = importlib.util.spec_from_file_location(
    "decision_figures", ROOT / "decision_study/figures/render.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
# v46 visual specification; numeric sources are unchanged.
INK, SUB, TEAL, NAVY, VIOLET = '#173247', '#526A7C', '#007F7B', '#28527A', '#8060A8'
ORANGE, EDGE, GREY, PALE = '#C26032', '#D4E0E7', '#788B9C', '#F1F5F8'
for key in ('INK','SUB','TEAL','NAVY','VIOLET','ORANGE','EDGE','GREY','PALE'):
    setattr(g, key, globals()[key])
g.AQUA = '#E3F2F0'
g.mpl.rcParams.update({'font.size':8.8, 'text.color':INK, 'svg.hashsalt':'PRW-v46',
                      'svg.fonttype':'none', 'pdf.fonttype':42})
rule, num = g.rule, g.number
INPUTS = set()
PLOT_ROWS = []
FIGURE = None

def text(ax,x,y,s,fs=8.8,c=INK,bold=False,ha='left'):
    return ax.text(x,y,s,ha=ha,va='center',fontsize=fs,color=c,
                   weight='bold' if bold else 'normal',zorder=8)

def read(name):
    path = ROOT/name
    INPUTS.add(path)
    return g.pd.read_csv(path, float_precision='round_trip')

def load_json(path):
    INPUTS.add(path)
    return json.loads(path.read_text(encoding='utf8'))

def band(ax, y, letter, heading, x=4, right=500):
    g.shade(ax, x, right, y, 22, PALE)
    text(ax, x+4, y, letter.upper(), 12.2, INK, True)
    text(ax, x+21, y, heading, 10.0, INK, True)

def interval(ax, x, y, lo, hi, decimals=3):
    label = f'[{num(lo,decimals,False)}, {num(hi,decimals,False)}]'
    text(ax, x, y, label, 8.7, SUB, ha='right')

def field(ax, top, rows, axis, ticks, step=17, x1=154, x2=343, digits=3, td=1, panel=''):
    """Pointwise paired intervals are plotted without re-estimation or clipping."""
    y1, y2 = top - step/2, top + step*(len(rows)-.5)
    scale = g.forest(ax, x1, x2, y1, y2, axis, ticks, td, ticksize=8.3)
    for j, (label, estimate, lower, upper, color, emph) in enumerate(rows):
        y = top + j*step
        if emph:
            g.shade(ax, 4, 500, y, step-.3, g.AQUA)
        text(ax, 8, y, label, 8.8, INK, emph)
        shape = 'D' if color == TEAL else 'o'
        g.whisker(ax, scale, y, estimate, lower, upper, color,shape,6.0 if emph else 5.4)
        text(ax, 401, y, num(estimate, digits), 8.9, color, True, 'right')
        interval(ax, 496, y, lower, upper, digits)
        PLOT_ROWS.append(dict(figure=FIGURE,panel=panel,label=label,
                             estimate=estimate,lower=lower,upper=upper,unit='P@25 percentage points'))

def headings(ax, y, metric):
    text(ax, 401, y, metric, 8.5, SUB, True, 'right')
    text(ax, 496, y, '95% interval', 8.5, SUB, True, 'right')


def record_s6(panel,label,value,lower='',upper='',unit='P@25'):
    PLOT_ROWS.append(dict(figure='S6',panel=panel,label=label,estimate=value,
                         lower=lower,upper=upper,unit=unit))

def plot_s7():
    df = read('fixed_target/PertRank_FixedTarget_SourceData.csv')
    df = df[(df.figure=='main') & df.plotted]
    assert (df.K==25).all() and (df.B_bar==30).all() and (df.B1==10).all()
    np.testing.assert_allclose(df['mean'], 100*df.raw_mean)
    np.testing.assert_allclose(df['low'], 100*df.raw_low)
    np.testing.assert_allclose(df['high'], 100*df.raw_high)
    ax = g.canvas(526)
    labels = {
        'a': ['GE − EE   |   E scoring', 'GG − EG   |   G scoring',
              'GG − EE   |   Both stages', 'Interaction'],
        'b': ['Panel 1   |   BA', 'Panel 1   |   CF', 'Panel 2   |   BA', 'Panel 2   |   CF'],
        'c': ['RPE1','K562','Jurkat','HepG2','Equal-source mean','Without RPE1'],
        'd': ['GE − EE   |   Revised rule', 'GG   |   Revised − original']
    }
    heights = [15, 139, 263, 421]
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
        headings(ax,y+22,'ΔP@25 (pp)')
        rows=[]
        for i, (lab,r) in enumerate(zip(labels[k],rec.to_dict('records'))):
            col = NAVY if r['target_panel']=='initial50' else TEAL
            rows.append((lab,r['mean'],r['low'],r['high'],col,k=='c' and i==4))
        if k=='d':
            field(ax,y+40,rows,(-.105,.155),[-.10,-.05,0,.05,.1,.15],step=18,td=2,panel=k.upper())
        else:
            field(ax,y+40,rows,(-.135,.466),[-.1,0,.1,.2,.3,.4],step=17,panel=k.upper())
    text(ax,8,514,'Whiskers: conditional 95% intervals. pp, percentage points.',8.0,SUB)
    return ax


def plot_s8():
    df = read('fixed_target/PertRank_FixedTarget_SourceData.csv')
    df = df[(df.figure=='source_detail') & df.plotted]
    assert (df.contrast=='total_geometry').all() and (df.K==25).all()
    np.testing.assert_allclose(df['mean'], 100*df.raw_mean)
    np.testing.assert_allclose(df['low'], 100*df.raw_low)
    np.testing.assert_allclose(df['high'], 100*df.raw_high)
    ax = g.canvas(496)
    for idx, k in enumerate('abcd'):
        rec=df[df.figure_panel==k]
        assert list(rec.label)==['RPE1','K562','Jurkat','HepG2','Equal-source mean']
        assert (rec.target_panel==('initial50' if idx<2 else 'new50')).all()
        np.testing.assert_allclose(rec['mean'].iloc[:4].mean(), rec['mean'].iloc[4])
        lab = 'BA' if idx%2==0 else 'CF'
        assert (rec.policy==lab).all()
        y=15+116*idx
        band(ax,y,k,f'Panel {1+idx//2}   |   {lab}   |   GG − EE')
        headings(ax,y,'ΔP@25 (pp)')
        rows=[(r['label'],r['mean'],r['low'],r['high'],
               NAVY if idx<2 else TEAL, i==4)
              for i,r in enumerate(rec.to_dict('records'))]
        field(ax,y+27,rows,(-.265,1.07),[-.25,0,.25,.50,.75,1],step=14.8,x1=127,td=2,panel=k.upper())
    text(ax,8,484,'Whiskers: conditional 95% intervals; both panels share the same cell reservoirs.',8.0,SUB)
    return ax


def plot_s6():
    ax=g.canvas(462)
    curve=read('figures/d4_raw_depth_curve.csv')
    depth=load_json(ROOT/'figures/figure_values.json')['d4_depth']
    diff=read('figures/depth_interaction.csv').set_index('contrast')
    query=read('application/CTLA4_summary.csv').set_index('direction')
    tr=read('figures/panel_transfer.csv')
    tr=tr[tr.units=='delta_P25'].set_index('quantity')
    band(ax,15,'A','D4 resting cells: input depth equivalent to 20-cell weighting')
    for y, l, t, t2 in [(171,'b','D3: performance by depth','D4 stimulated: CTLA4'),
                        (320,'d','From screen to shortlist','D3 panel in stimulated D4')]:
        band(ax,y,l,t,1,247)
        band(ax,y,chr(ord(l)+1),t2,257,503)
    # The left plot and right table use the same two interpolated crossings.
    np.testing.assert_allclose(depth['raw_curve'], curve.P25)
    for r in curve.to_dict('records'):
        record_s6('A',f"unweighted_{r['input_cells']}_cells",r['P25'])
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
        text(ax,271,y,'PRW (G)' if name=='PertRank' else name,9.2,INK)
        text(ax,403,y,num(n,2,False),9.5,color,True,'right')
        lo,hi = [end['value'] for end in row['conditional_inverse_95_endpoints']]
        record_s6('A',name+'_equivalent_cells',n,lo,hi,'cells')
        record_s6('A',name+'_20cell_precision',v)
        interval(ax,499,y,lo,hi,2)
    text(ax,134,147,'Unweighted cells per candidate',9,SUB,ha='center')
    text(ax,256,45,'20-cell method',9,NAVY,True)
    text(ax,403,45,'Cells',9,NAVY,True,'right')
    text(ax,499,45,'95% inverse range',8.1,NAVY,True,'right')
    rule(ax,256,56,500,56)
    rule(ax,256,104,500,104)
    delta = depth['paired_metric_equivalent_depth_difference']
    diff_bounds = [end['value'] for end in delta['conservative_conditional_inverse_95_envelope']]
    text(ax,256,117,'Paired difference',9.1,INK,True)
    text(ax,403,117,num(delta['point'],2),9.5,TEAL,True,'right')
    interval(ax,499,117,*diff_bounds,decimals=2)
    record_s6('A','paired_equivalent_depth_difference',delta['point'],*diff_bounds,'cells')
    # b: paired change by depth
    text(ax,4,194,'Ranking cells per candidate',9,SUB)
    scale=g.forest(ax,60,189,206,274,(-.022,.032),[-.02,0,.02],2,ticksize=8.5)
    for i,label in enumerate(['20','50','100']):
        y=217+23*i
        v=diff.loc['n'+label]
        record_s6('B','n'+label,v.point,v.lower_95,v.upper_95)
        text(ax,4,y,label+' cells',9,INK)
        g.whisker(ax,scale,y,v.point,v.lower_95,v.upper_95,TEAL,size=5.7)
        text(ax,243,y,num(v.point,4),9,TEAL,True,'right')
    text(ax,122,300,'PRW (G) − ASH, ΔP@25',8.9,SUB,ha='center')
    # c: CTLA4 expected precision for two directions
    text(ax,262,194,'P@25',9,SUB)
    for x,lab,col in [(319,'Euclidean',NAVY),(407,'PRW (G)',TEAL)]:
        g.shade(ax,x,x+10,194,7,col,z=2)
        text(ax,x+14,194,lab,8.5,col,True)
    x=g.forest(ax,312,447,206,274,(0,.7),[0,.2,.4,.6],1,ticksize=8.5)
    for i,side in enumerate(['up','down']):
        y=222+36*i
        text(ax,262,y,side.capitalize(),9,INK,True)
        for off,key,col in [(-7,'Euclidean_P25',NAVY),(7,'PertRank_P25',TEAL)]:
            v=query.loc[side,key]
            record_s6('C',side+'_'+key,v)
            g.shade(ax,x(0),x(v),y+off,9,col,z=2)
            text(ax,493,y+off,num(v,2,False),9,col,True,'right')
    text(ax,382,300,'First fixed input',8.9,SUB,ha='center')
    # d: the reference is attached only after ranking.
    assert (query.candidates==561).all()
    record_s6('D','candidates',561,unit='candidates')
    record_s6('D','input_cells',20,unit='cells')
    record_s6('D','shortlist_size',25,unit='candidates')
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
        text(ax,63,y,detail,8.7)
    # e: transfer across state and donor
    text(ax,262,347,'PRW (G) minus comparator, ΔP@25',9,SUB)
    x=g.forest(ax,335,447,359,430,(0,.1),[0,.05,.1],2,ticksize=8.5)
    for i,(comparator,lab,c) in enumerate([('raw','Unweighted',GREY),
                                            ('Euclidean','Euclidean',NAVY),
                                            ('PR_M','Pearson',VIOLET)]):
        v=tr.loc['PertRank-'+comparator]
        record_s6('E',comparator,v.point,v.lower_95,v.upper_95)
        y=371+23*i
        text(ax,262,y,lab,9,INK)
        g.whisker(ax,x,y,v.point,v.lower_95,v.upper_95,c,size=5.5)
        text(ax,501,y,num(v.point,4),8.8,c,True,'right')
    text(ax,8,451,'Conditional uncertainty; panel A reports inverse ranges (see Figure S6 caption).',8.0,SUB)
    return ax


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,required=True)
    out=ap.parse_args().out_dir
    out.mkdir(exist_ok=True,parents=True)
    for n,draw in [(6,plot_s6),(7,plot_s7),(8,plot_s8)]:
        FIGURE = f'S{n}'
        fig=draw().figure
        fig.canvas.draw()
        for ax in fig.axes:
            for t in ax.texts:
                box=t.get_window_extent()
                assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=fig.bbox.width+.5 and box.y1<=fig.bbox.height+.5, (n,t.get_text(),box)
        stem=out/f'Supplementary_Figure_{n}'
        fig.savefig(stem.with_suffix('.pdf'),metadata={'CreationDate':None,'ModDate':None,'Creator':'PRW v46 figure refinement'})
        fig.savefig(stem.with_suffix('.svg'),metadata={'Date':None})
        fig.savefig(stem.with_suffix('.png'),dpi=200)
        g.plt.close(fig)
        print(stem.name)
    with (out/'S6_S8_inputs.json').open('w') as f:
        json.dump([{'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(INPUTS)],f,indent=2)
    for filename,rows in [('S6_plot_values.csv',[r for r in PLOT_ROWS if r['figure']=='S6']),
                          ('S7_S8_plot_values.csv',[r for r in PLOT_ROWS if r['figure']!='S6'])]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
