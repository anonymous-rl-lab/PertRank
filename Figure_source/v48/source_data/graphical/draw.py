"""Render the 7-inch vector and 300-dpi graphical abstract from local data."""
from pathlib import Path
import csv, argparse, random, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Ellipse

def draw(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    with Path(__file__).with_name('estimates.csv').open(encoding='utf-8') as f:
        data={r['quantity']:float(r['value']) for r in csv.DictReader(f)}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,
                         'svg.fonttype':'none','svg.hashsalt':'PRW-v46','pdf.fonttype':42,'axes.linewidth':0,'savefig.facecolor':'white'})
    fig=plt.figure(figsize=(7,7),facecolor='white')
    a=fig.add_axes([0,0,1,1])
    a.set(xlim=(0,504),ylim=(504,0))
    a.set_axis_off()
    ink='#173247'; navy='#28527A'; teal='#007F7B'; orange='#C26032'
    muted='#526A7C'; sky='#F1F5F8'; pale='#E6F3F1'; line='#D4E0E7'
    def label(x,y,t,fs=9,c=ink,b=False,h='center',z=8):
        return a.text(x,y,t,fontsize=fs,color=c,fontweight='bold' if b else 'normal',
                      ha=h,va='center',zorder=z)
    def rect(x,y,w,h,c,z=1):
        a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',zorder=z))
    def dot(x,y,r,c,z=5):
        a.add_patch(Circle((x,y),r,facecolor=c,edgecolor='none',zorder=z))
    def bar(x,y,u,v,c,w=1.0,z=4,ls='-'):
        a.plot([x,u],[y,v],c=c,lw=w,zorder=z,solid_capstyle='round',ls=ls)
    def arrow(x,y,u,v,c):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=c,mutation_scale=10,
                                     linewidth=1.15,shrinkA=0,shrinkB=0,zorder=4))
    def signed(x,k):
        return f'{x:+.{k}f}'.replace('-','−')
    label(17,22,'PRW',21,teal,True,'left')
    label(91,14,'Profile reliability guides',13.5,ink,True,'left')
    label(91,30,'perturbation screening',13.5,ink,True,'left')
    rect(0,42,504,94,'#F0F6F7')

    # Schematic: a dominant direction of variation in matched controls.
    rng=random.Random(42)
    for w,h in [(97,30),(66,20)]:
        a.add_patch(Ellipse((78,72),w,h,angle=-23,fc='none',ec='#9FC7C5',lw=.8,zorder=3))
    for j in range(41):
        x=max(-37,min(37,rng.gauss(0,21)))
        y=max(-10,min(10,rng.gauss(0,6.5)))
        dot(78+.92*x+.39*y,72-.39*x+.92*y,1.5,'#64AAA1',3)
    arrow(34,91,122,53,teal)
    label(78,109,'Matched controls',10.6,ink,True)
    label(78,123,'Estimate shared directions',8.8,muted)
    arrow(143,72,174,72,navy)
    for y,n,w,c in [(63,'Effect',67,teal),(82,'Noise',24,navy)]:
        label(231,y,n,8.8,muted,False,'right')
        rect(238,y-4,72,8,'#D2E0E3')
        rect(238,y-4,w,8,c)
    label(251,109,'Profile reliability',10.6,ink,True)
    label(251,123,'Weigh effect against noise',8.6,muted)
    arrow(327,72,358,72,navy)
    for i,w in enumerate([71,54,46,31,17]):
        col=teal if i<3 else '#8298AB'
        dot(391,54+9*i,2.4,col)
        rect(398,51.8+9*i,w,4.4,col)
    bar(381,76.5,474,76.5,muted,.8,5,'--')
    label(427,109,'Rank candidates',10.6,ink,True)
    label(427,123,'Weight × gene or program effect',8.5,muted)

    label(17,156,'Control geometry changes who enters a shortlist',12.6,ink,True,'left')
    label(17,173,'Illustrative comparisons with Euclidean weighting at fixed raw effects',9.5,muted,False,'left')
    bar(250,190,250,328,line,.8)
    label(129,194,r'Lower $\it{GBP1}$ expression',11.5,ink,True)
    label(129,209,'T cell screen  •  donor D1',9,muted)
    label(377,194,'IFN-γ response program',11.5,ink,True)
    label(377,209,'sci-Plex3  •  raw program readout',9,muted)
    label(54,227,'Euclidean (E)',9.1,muted,True)
    label(200,227,'PRW (G)',9.1,muted,True)
    rect(17,236,220,28,pale)
    for symbol in ['EGR3','ZNF217','STAT1','IRF9']:
        rank1=int(data[symbol+'_E']); rank2=int(data[symbol+'_G'])
        col=teal if rank2<=10 else '#6C8190'
        y1={8:243,9:257,11:276,17:290}[rank1]
        y2={8:243,9:257,15:276,17:290}[rank2]
        label(19,y1,r'$\it{'+symbol+r'}$',9,col,True,'left')
        label(76,y1,str(rank1),9,col,True)
        label(176,y2,str(rank2),9,col,True)
        label(235,y2,r'$\it{'+symbol+r'}$',9,col,True,'right')
        bar(88,y1,164,y2,col,1.55,3 if rank2<=10 else 2)
        dot(88,y1,2.3,col);dot(164,y2,2.3,col)
    bar(17,266,237,266,muted,.7,5,'--')
    label(129,306,'Top-10 hits in independent RNA data',8.8,muted)
    label(129,322,f"{int(data['hits_E'])} of 10   →   {int(data['hits_G'])} of 10",13.2,teal,True)
    label(377,227,'Response in a held-out culture (control SD)',9.1,muted,True)
    zero=404
    bar(zero,237,zero,275,line,.95)
    for y,n,k,c in [(246,'Entering','enter_SD',teal),(266,'Displaced','leave_SD',orange)]:
        v=data[k]
        label(265,y,n,8.8,muted,False,'left')
        rect(zero,y-5,v*475,10,c,4)
        label(zero+v*475+(5 if v>0 else -5),y,signed(v,5),9.0,c,True,'left' if v>0 else 'right')
    label(377,287,f"{data['replaced']*10/data['seats']:.0f} of 10 compounds replaced per list on average",8.6,muted)
    label(377,306,'Mean gain across 12 lists',8.8,muted)
    gain=(data['enter_SD']-data['leave_SD'])*data['replaced']/data['seats']
    label(377,322,signed(gain,5)+' SD',13.2,teal,True)
    bar(16,340,488,340,line,.9)
    label(17,358,'Follow-up depth gains depend on the final score',12.4,ink,True,'left')
    label(17,375,'Four cell lines  •  two 50-gene panels  •  same recipients and cell budget',9.4,muted,False,'left')
    label(101,398,'Follow-up cells',9.2,muted,True)
    for y,caption in [(421,'Even'),(452,'Priority')]:
        label(18,y,caption,9,ink,True,'left')
    for x in range(4):
        for j in range(3):
            dot(76+26*x,430-j*8,3.0,'#90A9B9')
        for j in range(5-x if x<2 else 4-x):
            dot(76+26*x,470-j*7,3.0,teal)
    bar(184,393,184,471,line,.7)
    label(203,397,'Final score',9.3,muted,True,'left')
    label(355,397,'Panel 1',9.3,muted,True)
    label(444,397,'Panel 2',9.3,muted,True)
    for y,title,k in [(419,'Raw effect','raw'),(440,'Euclidean weight','euc'),(461,'PRW (G) weight','geo')]:
        label(203,y,title,9.4,ink,True,'left')
        for x,p in [(355,'P1'),(444,'P2')]:
            v=data[k+'_'+p]
            label(x,y,signed(v,3),10.6,teal if v>0 else orange,True)
    rect(0,481,504,23,ink,1)
    label(252,492,'Priority-based minus even depth  •  change in P@25 (percentage points)',9.4,'white',True)

    fig.savefig(out/'Graphical_Abstract.pdf',metadata={'Title':'PRW: Profile reliability guides perturbation screening','CreationDate':None,'Creator':'PRW v46 figure renderer'})
    fig.savefig(out/'Graphical_Abstract.png',dpi=300,metadata={'Title':'PRW: Profile reliability guides perturbation screening'})
    fig.savefig(out/'Graphical_Abstract.svg',metadata={'Date':None,'Title':'PRW graphical abstract'})
    fig.canvas.draw()
    for item in a.texts:
        b=item.get_window_extent()
        assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.width and b.y1<=fig.bbox.height, item.get_text()
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir')
    draw(parser.parse_args().output_dir)

