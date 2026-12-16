"""Render Figure 5 from small retained tables; optionally pass --results REPLAY_DIR."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("output",type=Path)
p.add_argument("--results",type=Path,default=base/'reference',help="Depth replay tables; selection uses existing paired profile tables.")
args=p.parse_args()
dest=args.output.resolve()
if dest==base or base in dest.parents:
    p.error("Use an output folder outside the depth module.")
dest.mkdir(exist_ok=True,parents=True)
d=args.results
profile=pd.read_csv(base.parent/'decision_study/profile/results/paired.csv')
panel=pd.read_csv(base.parent/'decision_study/allocation/results/contrasts.csv')
grid=pd.read_csv(d/'eight_settings.csv')
sensitivity=pd.read_csv(d/'sensitivity.csv')
ink='#173247';blue='#28527A';sea='#007F7B';gray='#526A7C'
line='#D4E0E7';stripe='#F1F5F8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'PRW-v46',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,
                     'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0,
                     'text.color':ink,'xtick.color':gray,'ytick.color':ink})
fig=plt.figure(figsize=(7,6.85))
def label(x,y,s,sz=8.5,weight='normal',color=ink,ha='left'):
    fig.text(x,y,s,fontsize=sz,fontweight=weight,color=color,ha=ha,va='center')
def title(x,y,letter,s):
    label(x,y,letter,12.4,'bold');label(x+.037,y,s,10.0,'bold')
def divide(y):
    fig.add_artist(Line2D([.015,.984],[y,y],transform=fig.transFigure,color=line,lw=.8))
def fmt(x):
    return f"{x:+.3f}".replace('-','−')
panels=[('P1',blue,'o'),('P2',sea,'D')]
rows=[]
def vals(block,k,pid):
    if block=='A':
        if k=='BA-wM':
            f=panel[(panel.panel==pid)&(panel.width==50)&(panel.arm=='Reliability')].iloc[0]
            y=(f.delta_pp,f.family_low_pp,f.family_high_pp)
            level="Bonferroni family 95%"
        else:
            f=profile[(profile.panel==pid)&(profile.metric=='p25')&(profile.contrast==k)].iloc[0]
            y=(f.point,f.lo,f.hi);level="pointwise 95%"
    elif block in ('B','C'):
        f=grid[(grid.B==30)&(grid.width==45)&(grid.panel==pid)&(grid.contrast==k)].iloc[0]
        y=(f['mean'],f.lo,f.hi);level="pointwise 95%"
    else:
        f=sensitivity[(sensitivity.panel==pid)&(sensitivity.metric=='pp')&(sensitivity.contrast==k)].iloc[0]
        y=(f.avg,f.lo,f.hi);level="pointwise 95%"
    rows.append((block,pid,k,'control SD' if block=='C' else 'pp',*y,level))
    return y
def forest(block,rect,names,keys,limits,ticks,unit,nums=False):
    x,y,w,h=rect
    ax=fig.add_axes(rect)
    ax.set_xlim(limits);ax.set_ylim(-.5,len(keys)-.5)
    ax.set_xticks(ticks);ax.tick_params(axis='both',pad=3,labelsize=8.3)
    ax.set_yticks(np.arange(len(keys))[::-1],names)
    ax.set_xlabel(unit,labelpad=4,fontsize=8.3,color=ink)
    for t in ticks:
        ax.axvline(t,lw=0.85 if t==0 else .5,color='#6D8695' if t==0 else line,zorder=0)
    if nums:
        for j,(pname,col,_) in enumerate(panels):
            label(.833+.103*j,y+h+.018,pname,8.3,'bold',col,'center')
    for t,k in enumerate(keys):
        loc=len(keys)-1-t
        yy=y+h*(loc+.5)/len(keys)
        if t%2==0:
            ax.axhspan(loc-.5,loc+.5,color=stripe,zorder=-1)
        for j,(pname,col,mk) in enumerate(panels):
            mu,lo,hi=vals(block,k,pname)
            ax.errorbar(mu,loc+.164-j*.328,xerr=[[mu-lo],[hi-mu]],color=col,fmt=mk,ms=4.6,lw=1.05,
                        capsize=1.9,elinewidth=1.1,markeredgewidth=.6,markeredgecolor='white')
            if nums:label(.833+.103*j,yy,fmt(mu),8.5,'bold',col,'center')
title(.013,.972,'A','Selecting recipients for follow-up')
label(.705,.971,'●  Panel 1',8.4,'bold',blue);label(.862,.971,'◆  Panel 2',8.4,'bold',sea)
label(.051,.930,'Targeted rules select ~40% of candidates; uniform sampling adds cells to all.',8.4,color=gray)
forest('A',[.324,.706,.441,.183],
       ['Reliability − uniform','BA − uniform','Reliability − energy','BA − reliability'],
       ['wM-Uniform','BA-Uniform','wM-aM','BA-wM'],(-.24,3.06),[0,1,2,3],'Difference in P@25 (pp)',True)
divide(.632)
title(.013,.597,'B','Precision at fixed coverage')
title(.554,.597,'C','Directed reference response')
label(.051,.554,'Same 45% of candidates; priority-based depth minus even depth, by final scoring rule.',8.4,color=gray)
forest('B',[.195,.353,.308,.172],['Raw effect','Euclidean (E)','PRW (G)'],['raw_pp','euc_pp','delta_pp'],(-.38,.69),[-.3,0,.3,.6],'Change in P@25 (pp)')
forest('C',[.594,.353,.373,.172],[],['raw_SD','euc_SD','delta_SD'],(-.00155,.00315),[-.001,0,.001,.002,.003],'Change in response (control SD)')
divide(.277)
title(.013,.240,'D','Depth assignment and final weights')
forest('D',[.324,.076,.441,.133],
       ['Priority depths','Shuffled depths','Priority, pilot weights'],
       ['weighted','shuffled','fixed_pilot_weight'],(-.44,.72),[-.4,-.2,0,.2,.4,.6],'Change from even depth in P@25 (pp)',True)
fig.canvas.draw()
for t in fig.texts:
    bb=t.get_window_extent()
    assert bb.x0>=-.5 and bb.y0>=-.5 and bb.x1<=fig.bbox.width+.5 and bb.y1<=fig.bbox.height+.5, (t.get_text(),bb)
fig.savefig(dest/'Figure_5.pdf',metadata={'Title':'Selection of follow-up recipients and allocation of sampling depth','Creator':'PRW v46 figure revision','CreationDate':None,'ModDate':None})
fig.savefig(dest/'Figure_5.svg')
fig.savefig(dest/'Figure_5.png',dpi=200)
pd.DataFrame(rows,columns=['panel_letter','query_panel','contrast','unit','estimate','low','high','conditional_interval']).to_csv(dest/'Figure_5_SourceData.csv',index=False)

