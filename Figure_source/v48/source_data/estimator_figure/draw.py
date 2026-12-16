"""Figure 2. Usage: python -B draw.py OUTPUT_DIR"""
import csv
import argparse
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'text.usetex':False,'svg.fonttype':'none','svg.hashsalt':'PRW-v46'})
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('output_dir',type=Path)
out=parser.parse_args().output_dir
out.mkdir(exist_ok=True,parents=True)
with Path(__file__).with_name('values.csv').open() as f:
    rows={(d['panel'],d['item'],d['comparison_or_input']):d for d in csv.DictReader(f)}
assert len(rows)==42
def get(p,item,key=''):
    d=rows.pop((p,item,key))
    scale=1 if p=='B' else 100
    return [scale*float(d[k]) if d[k] else None for k in ('estimate','lower95','upper95')]

INK='#173247';TEXT='#526A7C';MUTE='#788B9C';BLUE='#28527A';TEAL='#007F7B';RUST='#C26032';PURPLE='#8060A8'
TINT='#F1F5F8';MINT='#E1F3F0';GRID='#D4E0E7';ZERO='#8AA0AF'
W,H=504,480
fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
ax=fig.add_axes((0,0,1,1),xlim=(0,W),ylim=(H,0))
ax.axis('off')
def text(x,y,s,cl=INK,sz=8.5,bold=False,ha='left'):
    ax.text(x,y,s,color=cl,fontsize=sz,fontweight='bold' if bold else 'normal',
            ha=ha,va='center',zorder=10)
def line(x1,y1,x2,y2,c=GRID,lw=.7,z=1):
    ax.plot([x1,x2],[y1,y2],c=c,lw=lw,solid_capstyle='butt',zorder=z)
def band(x,y,w,h,c=TINT,z=2):
    ax.add_patch(Rectangle((x,y-h/2),w,h,facecolor=c,edgecolor='none',zorder=z))
def title(x,y,p,s):
    text(x,y,p,INK,12.4,True)
    text(x+16,y,s,INK,10.0,True)
def strip(x,y,s,c=TINT):
    band(x,y,241,14,c)
    text(x+5,y,s,INK,8.2,True)
def ticks(x,X,y,Y,a,b,t,fmt='g'):
    scale=lambda z:x+(X-x)*(z-a)/(b-a)
    for i in t:
        xx=scale(i)
        line(xx,y,xx,Y,ZERO if i==0 else GRID,.8 if i==0 else .53)
        text(xx,Y+8,format(i,fmt).replace('-','−'),TEXT,7.9,ha='center')
    line(x,Y,X,Y,'#ABC0CC')
    return scale
def mark(x,y,c,ms=5,style='o',opened=False):
    ax.plot(x,y,ls='',marker=style,mfc='white' if opened else c,mec=c if opened else 'white',
            ms=ms,mew=.8 if opened else .45,zorder=7)
def point(xnum,scale,y,values,c,marker='o'):
    v,l,h=values
    assert l<=v<=h
    line(scale(l),y,scale(h),y,c,1.3,4)
    for i in (l,h): line(scale(i),y-2.3,scale(i),y+2.3,c,.8,4)
    mark(scale(v),y,c,5.45,marker)
    text(xnum,y,f'{v:+.3f}'.replace('-','−'),c,8.15,True,'right')
def inputs(scale,y,vals):
    assigned=[]
    for x in sorted(map(scale,vals)):
        lev=next(k for k in (0,1,2,3) if all(level!=k or x-a>4.0 for a,level in assigned))
        assigned.append((x,lev))
    for a,lev in assigned:
        mark(a,y+4.4*lev,RUST,3.25,opened=True)

title(4,10,'A','D4  |  Geometry − Euclidean')
title(259,10,'B','D4  |  Mean precision across states')
text(8,28,'20 cells per target',TEXT,8.2)
mark(110,28,TEAL)
text(116,28,'Mean',TEAL,8.0)
mark(150,28,RUST,3.25,opened=True)
text(156,28,'Individual inputs',RUST,8.0)
scale=ticks(81,196,40,159,0,3,[0,1,2,3])
for j,(lab,y) in enumerate([('Rest',43),('Stimulated',66),('D3 panel',91),('Original',131),('FR rank 300',150)]):
    v=get('A',lab)
    if j<2:
        vals=[get('A',lab,'Input '+str(i))[0] for i in range(1,6)]
        assert abs(sum(vals)/5-v[0])<1e-10
        inputs(scale,y+6.35,vals)
    text(74,y+4 if j<2 else y,('Stim. (D3 set)' if j==2 else lab),TEXT,8.35,ha='right')
    point(243,scale,y,v,TEAL if j<3 else BLUE,'o' if j<3 else 'D')
strip(4,112,'By readout  ·  mean across both states')
text(141,183,'Change in P@25 (pp)',INK,8.5,ha='center')
strip(259,28,'D4 panels  ·  five inputs per state')
scale=ticks(331,466,39,159,0,.40,[0,.10,.20,.30,.40],'.1f')
for i,lab in enumerate(['PertRank','Euclidean','FR rank 100','ASH','Unweighted','rvalues']):
    val=get('B',lab)[0]
    c=[TEAL,BLUE,PURPLE,RUST,MUTE,MUTE][i]
    y=49+19.9*i
    text(325,y,'PRW (G)' if lab=='PertRank' else lab,TEXT,8.5,ha='right')
    band(331,y,scale(val)-331,10.8,c,5)
    text(499,y,f'{val:.3f}',c,8.25,True,'right')
text(398,183,'P@25',INK,8.5,ha='center')
line(4,195,500,195)
title(4,214,'C','External RNA  |  Native workflows')
title(259,214,'D','External RNA  |  Component contrasts')
for p,X,limits,ts,groups,spacing,start,step in [
    ('C',4,(-.65,5),[0,1,2,3,4,5],[
        ('FR rank 300','PRW (G) − FR rank 300',TEAL),
        ('ASH','PRW (G) − ASH',TEAL),
        ('rvalues','PRW (G) − rvalues',TEAL)
    ],73.6,235,19.0),
    ('D',259,(-1.6,2.25),[-1,0,1,2],[
        ('Geometry at original readout','Geometry − Euclidean  ·  original',TEAL),
        ('Geometry at FR rank 300','Geometry − Euclidean  ·  FR rank 300',TEAL),
        ('Geometry at compressed readout','Geometry − Euclidean  ·  compressed',TEAL),
        ('Original minus compressed at geometry','Original − compressed  ·  geometry weights',RUST)
    ],55.2,235,13.3)]:
    sc=ticks(X+25,X+195,235,450,*limits,ts)
    for j,(key,label,c) in enumerate(groups):
        y=start+j*spacing
        strip(X,y,label,TINT if p=='C' else (MINT if c==TEAL else '#F9EBE3'))
        for k,d in enumerate(['D1','D2','D3']):
            yy=y+14.8+k*step if p=='D' else y+17.5+k*step
            text(X+5,yy,d,TEXT,8.2)
            point(X+239,sc,yy,get(p,d,key),c,'o' if c==TEAL else 'D')
    text(X+110,469,'Change in P@10 (pp)',INK,8.5,ha='center')
assert not rows
fig.canvas.draw()
for t in ax.texts:
    b=t.get_window_extent()
    assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.width and b.y1<=fig.bbox.height,t.get_text()
fig.savefig(out/'Figure_2.pdf',metadata={'Title':'Effect estimation and ranking across two references','CreationDate':None,'ModDate':None,'Creator':'PRW v46 figure revision'})
fig.savefig(out/'Figure_2.svg')
fig.savefig(out/'Figure_2.png',dpi=200)
plt.close(fig)

