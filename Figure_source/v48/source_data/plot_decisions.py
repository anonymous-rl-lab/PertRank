#!/usr/bin/env python3
"""Plot Figure S9 from display ledgers and D4 per-input scores.

python source_data/plot_decisions.py --data-dir source_data --out-dir figures
Python 3.10+, matplotlib 3.8+, numpy 1.24+. No fitting or resampling.
Each row of single_stage_plot_values.csv names the underlying file or SI table.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import csv
import argparse
import hashlib
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Ellipse
mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                     "font.size":8.5,"text.color":"#173247","mathtext.default":"it",
                     "axes.unicode_minus":True,"svg.fonttype":"none","svg.hashsalt":"PRW-v46"})
INK='#173247';MUTE='#526A7C';NAVY='#28527A';TEAL='#007F7B';PURPLE='#8060A8'
ORANGE='#C26032';LIGHT='#D4E0E7';GREY='#F1F5F8';MINT='#E3F2F0';LILAC='#F0ECF6'
BLUE='#EEF3F7';PEACH='#F9EEE6';RED='#A14B33';MID='#788B9C'
INPUTS=set()
DRAWN=[]
def read(p):
    INPUTS.add(Path(p))
    with open(p,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def panel(k):
    return [r for r in ledger if r["panel"]==k]
def values(q):
    return np.array([[float(row[key]) for key in ('estimate','lower','upper')]for row in panel(q)])
def setup(h):
    global fig,ax,H
    H=h
    fig=plt.figure(figsize=(7,h/72),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,504),ylim=(h,0))
    ax.set_axis_off()
def save(name):
    fig.canvas.draw()
    for t in ax.texts:
        r=t.get_window_extent()
        assert min(r.x0,r.y0)>=0 and r.x1<=fig.bbox.width and r.y1<=fig.bbox.height, (name,t.get_text())
    fig.savefig(out/name,metadata={'CreationDate':None,'ModDate':None,'Creator':'PRW v46 figure refinement'})
    fig.savefig((out/name).with_suffix('.svg'),metadata={'Date':None})
    fig.savefig((out/name).with_suffix('.png'),dpi=200)
    plt.close(fig)
def txt(x,y,t,s=8.5,c=INK,b=False,align='left',**kw):
    return ax.text(x,y,t,fontsize=s,fontweight='bold' if b else 'normal',
                   color=c,ha=align,va='center',linespacing=1.16,zorder=8,**kw)
def cen(x,y,t,s=8.5,c=INK,b=False,**kw):
    return txt(x,y,t,s,c,b,'center',**kw)
def line(x,y,X,Y,c=LIGHT,w=.65,ls='-',z=1):
    ax.plot([x,X],[y,Y],lw=w,color=c,ls=ls,zorder=z,solid_capstyle='butt')
def box(x,y,w,h,c=GREY,r=3,ec='none',lw=.5,z=0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                               facecolor=c,edgecolor=ec,linewidth=lw,zorder=z))
def pointer(x,y,X,Y,c=MUTE,lw=1.1,head=8):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=head,
                                 linewidth=lw,color=c,shrinkA=0,shrinkB=0,zorder=2))
def dot(x,y,c=TEAL,r=4.4,marker='o'):
    ax.plot(x,y,marker=marker,color=c,markersize=r,linestyle='none',markeredgecolor='white',
            markeredgewidth=.45,zorder=5)
def title(x,y,k,t):
    txt(x,y-.7,k.upper(),12.2,INK,True);txt(x+18.5,y,t,10.0,INK,True)
def interval(scale,y,row,c,marker='o'):
    mean,lo,hi=row
    DRAWN.append(dict(estimate=mean,lower=lo,upper=hi,unit='P@25 percentage points'))
    assert lo-1e-12<=mean<=hi+1e-12,(mean,lo,hi)
    a,b=scale(lo),scale(hi)
    line(a,y,b,y,c,1.18,z=3)
    for v in [a,b]:line(v,y-2.3,v,y+2.3,c,.8,z=3)
    dot(scale(mean),y,c,4.9,marker)
def ticks(x,X,y,Y,lo,hi,vs,fmt='.2f'):
    m=lambda v:x+(X-x)*(v-lo)/(hi-lo)
    for v in vs:
        line(m(v),y,m(v),Y,'#738B9B' if v==0 else '#DFE8EC',.8 if v==0 else .55)
        cen(m(v),Y+8.5,format(v,fmt).replace('-','−'),8.3,MUTE)
    line(x,Y,X,Y,'#ACBECA',.6)
    return m
def signed(n,dec=4):
    return f"{n:+.{dec}f}".replace('-','−')
def signed_pp(n,dec=4):
    # Use the same tie rounding as the accompanying supplemental tables.
    z=Decimal(str(n)).quantize(Decimal(1).scaleb(-dec),rounding=ROUND_HALF_UP)
    return f"{z:+.{dec}f}".replace('-','−')
PANELS=('P1','P2')
LINES=('RPE1','HepG2','Jurkat','K562_essential')
GROUPS=('changed','same','all')
GNAME=('Changed','Unchanged','Whole list')
GSHADE=(ORANGE,PURPLE,TEAL)
GMARK=('s','^','o')
def lookup_reversal(directory):
    """Read point estimates and their *paired* intervals; verify both decompositions."""
    rows=read(directory/'fixed_seats'/'reversal.csv')
    d={}
    for r in rows:
        k=tuple(r[z] for z in ('panel','source','contrast','group'))
        if k in d:raise ValueError('Duplicate row: '+str(k))
        d[k]=tuple(float(r[z]) for z in ('mean_pp','lower95_pp','upper95_pp'))
    # The denominator is 25 for every group. Do not sum marginal CI endpoints.
    for panel_id in PANELS:
        for src in ('ALL',)+LINES:
            for contrast in ['GE-EE','GG-EG','interaction']:
                changed,same,total,more,less=[d[panel_id,src,contrast,g][0] for g in GROUPS+('more','less')]
                assert np.isclose(changed,more+less,atol=1.e-8)
                assert np.isclose(total,changed+same,atol=1.e-8)
            for g in GROUPS:
                b,a,i=[d[panel_id,src,k,g][0] for k in ('GG-EG','GE-EE','interaction')]
                assert np.isclose(i,b-a,atol=1.e-8)
    # The full-list endpoints are shared with the original factorial chart.
    for r in read(directory/'Figure_3_SourceData.csv'):
        if (r['source'],r['panel'],r['mean_budget'],r['policy'])!=('Equal-source mean','c','30','BA'):
            continue
        p={'First 50':'P1','Second 50':'P2'}[r['query_panel']]
        k={'allocation_at_G':'GG-EG','allocation_at_E':'GE-EE','interaction':'interaction'}.get(r['estimate'])
        if k:
            assert np.isclose(float(r['display_mean']),d[p,'ALL',k,'all'][0],atol=1.e-8)
    return d
def plot9():
    setup(555)
    title(6,12,'A','Allocation–scoring interaction by candidate group')
    # Joint key: coloured symbols identify the terms, not significance.
    for x,lab,clr,marker in zip((13,152,312),('Changed cell counts','Unchanged cell counts','Whole list'),GSHADE,GMARK):
        dot(x,29,clr,5.4,marker);txt(x+7,29,lab,8.4,clr,True)
    txt(137,29,'+',10,MUTE,True)
    txt(296,29,'=',10,MUTE,True)
    txt(498,29,'K = 25 throughout',8.3,MUTE,False,'right')
    line(6,41,498,41)
    for x,lab in [(7,'Panel'),(49,'Cell line')]:txt(x,52,lab,8.3,MUTE,True)
    cen(201,52,'Interaction contributions (pp)',8.5,MUTE,True)
    for x,lab,clr in zip([340,405,469],GNAME,GSHADE):cen(x,52,lab,8.5,clr,True)
    scale=ticks(92,302,62,233,-.76,1.03,[-.6,-.3,0,.3,.6,.9],'.1f')
    for j,p in enumerate(PANELS):
        y0=73+88*j
        box(4,y0-10,40,83,BLUE,3)
        cen(24,y0+31.5,'Panel\n'+str(j+1),8.5,NAVY if j==0 else TEAL,True)
        for i,source in enumerate(LINES):
            y=y0+21*i
            txt(49,y,source.split('_')[0],8.5,INK)
            if i:line(47,y-10.5,498,y-10.5,'#E3EBEF',.45)
            for m,(g,clr,sym) in enumerate(zip(GROUPS,GSHADE,GMARK)):
                row=reversal[p,source,'interaction',g]
                assert -.76<=row[1]<=row[2]<=1.03
                interval(scale,y+(m-1)*5.6,row,clr,sym)
                cen([340,405,469][m],y,signed_pp(row[0],4),8.5,clr,m==2)
        if not j:line(6,148.5,498,148.5,'#A8BBC7',.8)
    line(6,253,498,253)
    title(6,265,'B','Mean interaction across the four screens')
    cen(204,282,'(GG − EG) − (GE − EE), pp',8.5,MUTE,True)
    cen(412,282,'Mean [95% interval], pp',8.5,MUTE,True)
    scale=ticks(95,313,291,386,-.35,.47,[-.3,-.15,0,.15,.30,.45])
    for j,p in enumerate(PANELS):
        y0=299+49*j
        box(3,y0-7,37,44,BLUE,3)
        cen(21.5,y0+15,'Panel\n'+str(j+1),8.5,NAVY if j==0 else TEAL,True)
        for i,(g,clr,sym) in enumerate(zip(GROUPS,GSHADE,GMARK)):
            y=y0+15*i
            txt(43,y,GNAME[i],8.5,clr,i==2)
            row=reversal[p,'ALL','interaction',g]
            assert -.35<=row[1]<=row[2]<=.47
            interval(scale,y,row,clr,sym)
            txt(370,y,signed_pp(row[0]),8.5,clr,True,'right')
            txt(379,y,'['+signed_pp(row[1])+', '+signed_pp(row[2])+']',8.5,INK)
        if not j:line(6,338.5,498,338.5,LIGHT,.7)
    line(6,406,498,406)
    for j,p in enumerate(PANELS):
        off=j*254
        title(off+6,418,'CD'[j],f'Panel {j+1}: allocation contrasts')
        for x,sym,clr,lab in zip([15,133],['D','o'],[NAVY,TEAL],['GE − EE: E score','GG − EG: G score']):
            dot(off+x,436,clr,5.3,sym);txt(off+x+7,436,lab,8.3,clr,True)
        scale=ticks(off+61,off+202,447,522,-.62,.62,[-.6,-.3,0,.3,.6],'.1f')
        for i,g in enumerate(GROUPS):
            y=459+i*25.5
            txt(off+6,y,GNAME[i],8.5,INK,i==2)
            for k,(sym,clr,contrast) in enumerate(zip(['D','o'],[NAVY,TEAL],['GE-EE','GG-EG'])):
                row=reversal[p,'ALL',contrast,g]
                assert -.62<=row[1]<=row[2]<=.62
                yk=y+(-5.3 if k==0 else 5.3)
                interval(scale,yk,row,clr,sym)
                txt(off+245,yk,signed_pp(row[0]),8.5,clr,True,'right')
            if i==1:line(off+6,y+12.75,off+245,y+12.75,LIGHT,.7)
        cen(off+126,545,'Contribution to ΔP@25 (pp)',8.5)
    save('Supplementary_Figure_9.pdf')
def main():
    global ledger,reversal,out
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out-dir',type=Path,default=Path('rendered'))
    args=p.parse_args();out=args.out_dir;out.mkdir(exist_ok=True,parents=True)
    ledger=[]  # S9 uses only the fixed-seat decomposition and factorial cross-check.
    reversal=lookup_reversal(args.data_dir)
    plot9()
    with (out/'S9_inputs.json').open('w') as f:
        json.dump([{'path':str(p.relative_to(args.data_dir)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(INPUTS)],f,indent=2)
    with (out/'S9_plot_values.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['order','estimate','lower','upper','unit']);w.writeheader()
        w.writerows(dict(order=i,**r) for i,r in enumerate(DRAWN))
if __name__=='__main__':main()
