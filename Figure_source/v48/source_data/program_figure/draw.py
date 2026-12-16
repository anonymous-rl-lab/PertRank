"""Draw Figure 4 from frozen program-response tables, without fitting or resampling.

Usage: python -B draw.py OUTPUT_DIR
All coordinates are in points on a 504-point-wide vector canvas.
"""
from pathlib import Path
import sys, json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]); out.mkdir(exist_ok=True,parents=True)
p=root/'programs'; m=root/'mechanism/results'
g=pd.read_csv(m/'all_lists.csv')
d3=pd.read_csv(p/'d3_tables/interaction/program_interactions.csv').set_index('program')
ext=json.loads((p/'external_summary.json').read_text())['contrasts']
programs=list(d3.index)
assert [n.split('_')[1] for n in programs]==['INTERFERON','TNFA','IL2','E2F','G2M','OXIDATIVE']
assert len(g)==216
INK='#173247'; MUTED='#526A7C'; BLUE='#28527A'; TEAL='#007F7B'
ORANGE='#C26032'; SLATE='#788B9C'; GRID='#D4E0E7'; BAND='#F1F5F8'; MINT='#E1F3F0'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.6,'pdf.fonttype':42,
    'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'PRW-v46','mathtext.fontset':'dejavusans'})
W,H=504,548
fig=plt.figure(figsize=(W/72,490/72),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));ax.axis('off')
ledger=[]
def text(x,y,s,sz=8.6,c=INK,b=False,ha='left'):
    return ax.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',ha=ha,va='center',zorder=8)
def band(x,y,w,h,c=BAND):
    ax.add_patch(Rectangle((x,y-h/2),w,h,facecolor=c,edgecolor='none',zorder=0))
def line(x,y,X,Y,c=GRID,lw=.7):
    ax.plot([x,X],[y,Y],color=c,lw=lw,zorder=1,solid_capstyle='butt')
def head(x,y,key,label):
    text(x,y,key,12.4,INK,True);text(x+18,y,label,10.0,INK,True)
def dot(x,y,c,marker='o',size=5.4):
    ax.plot(x,y,ls='',marker=marker,ms=size,mfc=c,mec='white',mew=.5,zorder=5)
def pm(value,n=4):return f'{value:+.{n}f}'.replace('-','−')
def record(panel,item,value,lo=None,hi=None,unit='control SD',source=''):
    ledger.append({'panel':panel,'item':item,'estimate':value,'lower':lo,'upper':hi,'unit':unit,'source':source})

head(8,14,'A','Program response in a held-out culture')
text(14,44,'sci-Plex3 · 72 lists',9.4,INK,True)
text(14,62,'3 cell lines × 2 culture orders',8.4,MUTED)
text(14,79,'6 programs × 2 directions',8.4,MUTED)
text(14,96,'10 compounds per list',8.4,MUTED)
# All method columns use their method colors; no column is presented as the winner.
columns=[(206,'Readout',INK),(294,'No weight',SLATE),(378,'Euclidean (E)',BLUE),(462,'PRW (G)',TEAL)]
for x,label,c in columns:text(x,44,label,8.6,c,True,'center')
arms=pd.read_csv(p/'external_method_scores.csv').set_index('arm')
for yy,label,key in [(70,'Raw','raw'),(96,'ASH','ash')]:
    band(183,yy,311,24)
    text(206,yy,label,8.8,BLUE if key=='raw' else ORANGE,True,'center')
    for x,suffix,c in [(294,'one',SLATE),(378,'w0',BLUE),(462,'wM',TEAL)]:
        value=arms.loc[key+'_'+suffix,'utility']
        text(x,yy,f'{value:.5f}',9.0,c,True,'center')
        record('A',key+'_'+suffix,value,source='programs/external_method_scores.csv')
text(494,117,'Mean directed response (control SD)',8.3,MUTED,False,'right')
line(8,129,496,129)

head(8,145,'B','D3  |  T cells')
head(302,145,'C','sci-Plex3  |  Compounds')
dot(166,145,BLUE);text(174,145,'Raw',8.4,BLUE,True)
dot(222,145,ORANGE,'D');text(230,145,'ASH',8.4,ORANGE,True)
names=['IFN-γ response','TNF–NF-κB','IL2–STAT5','E2F targets','G2M checkpoint','OXPHOS']
for panel,screen,left,right in [('B','D3',121,279),('C','sci-Plex3',324,493)]:
    scale=lambda value:left+(right-left)*(value+.068)/.172
    band(left,176,right-left,23,MINT)
    for value in [-.05,0,.05,.10]:
        line(scale(value),163,scale(value),307,'#8AA0AF' if value==0 else GRID,.85 if value==0 else .5)
        text(scale(value),320,('−0.05' if value<0 else '0' if value==0 else f'{value:.2f}'),8.3,MUTED,False,'center')
    for i,(pr,label) in enumerate(zip(programs,names)):
        yy=176+24*i
        if screen=='D3':text(114,yy,label,8.5,INK,False,'right')
        for readout,offset,c,mk in [('raw',-3.4,BLUE,'o'),('ASH',3.4,ORANGE,'D')]:
            if screen=='D3':
                k=readout.lower();mu,lo,hi=d3.loc[pr,[k+'_geometry',k+'_ci_low',k+'_ci_high']]
                source='programs/d3_tables/interaction/program_interactions.csv'
            else:
                rec=ext['geometry_on_'+readout+'_readout']['utility']['by_program'][pr]
                assert rec['conditional_interval_level']==.95
                mu=rec['estimate'];lo,hi=rec['conditional_interval']
                source='programs/external_summary.json'
            retained=g[(g.benchmark==screen)&(g.program==pr)&(g.readout==readout)].G_minus_E.mean()
            assert abs(mu-retained)<1e-12
            assert lo<=mu<=hi
            line(scale(lo),yy+offset,scale(hi),yy+offset,c,1.25)
            for value in (lo,hi):line(scale(value),yy+offset-1.8,scale(value),yy+offset+1.8,c,.7)
            dot(scale(mu),yy+offset,c,mk,5.3)
            record(panel,pr+' / '+readout,mu,lo,hi,source=source)
text(302,338,'Geometry − Euclidean at a fixed readout (control SD)',8.7,INK,False,'center')
line(8,351,496,351)

head(8,368,'D','IFN-γ by requested direction')
head(260,368,'E','All programs: list exchanges')
text(14,387,'Geometry − Euclidean (control SD)',8.3,MUTED)
text(266,387,'Places per ten; entrants minus displaced',8.3,MUTED)
for x,label in [(35,'Screen'),(105,'Query'),(169,'Raw'),(223,'ASH')]:
    text(x,405,label,8.5,INK,True,'center')
for x,label in [(288,'Screen'),(346,'Readout'),(406,'Places'),(470,'In − out')]:
    text(x,405,label,8.5,INK,True,'center')
v=pd.read_csv(root/'decision_study/checks/results/readout_swaps.csv')
for i in range(4):
    screen=['D3','sci-Plex3'][i//2];direction=['up','down'][i%2]
    yy=426+20*i
    band(9,yy,236,19,BAND if i<2 else '#EDF6F5')
    band(260,yy,235,19,BAND if i<2 else '#EDF6F5')
    text(14,yy,screen,8.4)
    text(105,yy,'Increase' if direction=='up' else 'Decrease',8.4,ha='center')
    for c,readout,x in [(BLUE,'raw',169),(ORANGE,'ASH',223)]:
        value=g[(g.benchmark==screen)&(g.program==programs[0])&(g.direction==direction)&(g.readout==readout)].G_minus_E.mean()
        text(x,yy,pm(value),8.5,c,True,'center')
        record('D',screen+' / '+direction+' / '+readout,value,source='mechanism/results/all_lists.csv')
    rr=['raw','ash'][i%2]
    row=v[(v.task==screen)&(v.readout==rr)].iloc[0]
    text(266,yy,screen,8.4)
    text(346,yy,['Raw','ASH'][i%2],8.4,[BLUE,ORANGE][i%2],True,'center')
    text(406,yy,f'{row.mean_replaced_slots:.2f}',8.5,ha='center')
    text(470,yy,pm(row.pooled_in_minus_out),8.5,INK,True,'center')
    assert abs(row.mean_replaced_slots/10*row.pooled_in_minus_out-row.delta_utility_G_minus_E)<1e-12
    record('E',screen+' / '+rr+' / places',row.mean_replaced_slots,unit='places per ten',source='decision_study/checks/results/readout_swaps.csv')
    record('E',screen+' / '+rr+' / in-minus-out',row.pooled_in_minus_out,source='decision_study/checks/results/readout_swaps.csv')
text(495,502,'In − out: control SD',8.3,MUTED,False,'right')
iv=pd.read_csv(m/'swaps_by_program.csv')
q=iv[(iv.program==programs[0])&(iv.benchmark=='sci-Plex3')&(iv.readout=='raw')&(iv.direction=='pooled')].iloc[0]
assert q.mass==24 and abs((q.in_mean-q.out_mean)*q.per_list/10-q.G_minus_E)<1e-11
text(12,516,'IFN-γ in sci-Plex3 · raw readout',8.6,BLUE,True)
text(12,536,f'{q.per_list:.0f} / 10 places × [{pm(q.in_mean,5)} − ({pm(q.out_mean,5)})] = {pm(q.G_minus_E,5)} SD',9.0,BLUE,True)
for name,value,unit in [('replacements_per_list',q.per_list,'places'),('entrants',q.in_mean,'control SD'),('displaced',q.out_mean,'control SD'),('net_list_gain',q.G_minus_E,'control SD')]:
    record('D calculation',name,value,unit=unit,source='mechanism/results/swaps_by_program.csv')
fig.canvas.draw()
for t in ax.texts:
    b=t.get_window_extent()
    assert b.x0>=-0.5 and b.y0>=-0.5 and b.x1<=fig.bbox.width+.5 and b.y1<=fig.bbox.height+.5,(t.get_text(),b)
fig.savefig(out/'Figure_4.pdf',metadata={'CreationDate':None,'ModDate':None,'Creator':'PRW v46 figure revision','Title':'Geometry and readout dependence of program nominations'})
fig.savefig(out/'Figure_4.svg')
fig.savefig(out/'Figure_4.png',dpi=200)
pd.DataFrame(ledger).to_csv(out/'Figure_4_SourceData.csv',index=False)
plt.close(fig)
