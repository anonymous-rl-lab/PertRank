"""Draw the control-geometry figures from the supplied tables.

The v48 Figure 1A adds two existing D3 matched contrasts to the workflow;
all Figure 1B–D and Figure 3 numerical inputs and layouts are unchanged.
"""
from pathlib import Path
import argparse
import json
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Ellipse
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
NAVY, TEAL, RUST = "#28527A", "#007F7B", "#C26032"
PURPLE, SLATE = "#8060A8", "#788B9C"
INK, TEXT, LIGHT = "#173247", "#526A7C", "#D4E0E7"
ICE, SEA, WHITE = "#F1F5F8", "#E1F3F0", "#FFFFFF"
plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
                     "font.size":8.7, "mathtext.fontset":"dejavusans", "svg.fonttype":"none", "svg.hashsalt":"PRW-v46"})

class Layout:
    """Use an explicit point grid so labels stay aligned between panels."""
    def __init__(self,height):
        self.fig = plt.figure(figsize=(504/72,height/72))
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set_xlim(0,540)
        self.ax.set_ylim(height,0)
        self.ax.axis("off")
    def text(self,x,y,s,fs=9,col=INK,b=False,ha="left",**kw):
        return self.ax.text(x,y,s,color=col,fontsize=max(8.2,fs),fontweight="bold" if b else "normal",
                            ha=ha,va="center",linespacing=1.22,**kw)
    def box(self,x,y,w,h,col):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor=col,edgecolor="none",lw=0))
    def line(self,x0,y0,x1,y1,col=LIGHT,lw=.8,**kw):
        self.ax.plot([x0,x1],[y0,y1],c=col,lw=lw,solid_capstyle="round",**kw)
    def arrow(self,x0,y0,x1,y1,col=TEXT,lw=1.1):
        self.ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",
                          mutation_scale=9,lw=lw,color=col,shrinkA=0,shrinkB=0))
    def dot(self,x,y,col,shape="o",size=6):
        self.ax.plot(x,y,marker=shape,markersize=size,mfc=col,mec=WHITE,mew=.65,lw=0)
    def header(self,x,y,letter,title):
        self.text(x,y,letter,12.4,INK,True)
        self.text(x+19,y,title,10.0,INK,True)
    def save(self,out,n,title,creator="PRW v46 figure revision"):
        self.fig.canvas.draw()
        for t in self.ax.texts:
            b=t.get_window_extent()
            assert b.x0>=-0.5 and b.y0>=-0.5 and b.x1<=self.fig.bbox.width+0.5 and b.y1<=self.fig.bbox.height+0.5, (n,t.get_text(),b)
        self.fig.savefig(out/f"Figure_{n}.pdf",metadata={"CreationDate":None,"ModDate":None,"Title":title,"Creator":creator})
        self.fig.savefig(out/f"Figure_{n}.svg")
        self.fig.savefig(out/f"Figure_{n}.png",dpi=200)
        plt.close(self.fig)

def signed(x,digits=3):
    return f"{x:+.{digits}f}".replace("-","−")


def figure_one(out):
    c=Layout(455)
    c.header(8,12,"A","Separate profile reliability from the target readout")
    # The two paths meet only at scoring. Figure 5 covers follow-up allocation.
    c.box(9,30,144,31,ICE)
    c.text(81,40,"Matched controls",9.6,NAVY,True,"center")
    c.text(81,53,"Control directions  "+r"$U$",8.7,TEXT,False,"center")
    c.box(9,69,144,35,ICE)
    c.text(81,79,"Shallow profile",9.6,NAVY,True,"center")
    c.text(81,94,"Effect and covariance",8.7,TEXT,False,"center")
    c.arrow(153,46,181,46,NAVY)
    c.arrow(153,87,181,87,NAVY)
    c.line(166,87,166,58,NAVY,1.1)
    c.arrow(166,58,181,58,NAVY)
    c.box(185,30,163,39,SEA)
    c.text(266.5,40,"Reliability weight  "+r"$w_{M,j}$",9.3,TEAL,True,"center")
    c.text(266.5,53,"Discount the same directions",8.4,INK,False,"center")
    c.text(266.5,64,"in effect and noise energies",8.2,INK,False,"center")
    c.box(185,77,163,27,"#FCEFE7")
    c.text(266.5,86,"Target readout  "+r"$r_{jq}$",9.1,RUST,True,"center")
    c.text(266.5,98,"Gene or program effect",8.3,INK,False,"center")
    c.arrow(348,48,379,56,TEAL,1.3)
    c.arrow(348,91,379,85,RUST,1.3)
    c.box(383,30,148,74,NAVY)
    c.text(457,42,"Directional score",9.5,WHITE,True,"center")
    c.text(457,62,r"$s_{jq}=d_q\, w_{M,j}\, r_{jq}$",11.8,WHITE,False,"center")
    c.line(398,75,516,75,"#7595B5",.7)
    c.text(457,85,"Rank eligible candidates",8.6,WHITE,False,"center")
    c.text(457,97,r"and retain the top $K$",8.6,WHITE,False,"center")
    a=pd.read_csv(SRC/'Figure_1A_contrasts.csv').set_index('contrast')
    for x,fixed,label,key,color,fill in [
        (9,'Original readout fixed','Geometry − Euclidean','G_minus_E',TEAL,SEA),
        (278,'Geometry weights fixed','Compressed − original','compressed_minus_original',RUST,'#FCEFE7')]:
        c.box(x,111,253,36,fill)
        c.text(x+9,121,fixed,8.6,INK,True)
        c.text(x+9,136,label,8.6,TEXT)
        c.text(x+243,135.5,signed(a.loc[key,'delta_pp'],2),12.4,color,True,'right')
    c.text(270,156,'D3 · 20 cells per perturbation · same-screen P@25 change (pp)',8.5,TEXT,False,'center')
    c.line(9,164,531,164)
    c.header(8,180,"B","Cell-cycle gene loading on control PCs in resting T cells")
    h=pd.read_csv(SRC/'Figure_1B_loadings.csv',index_col=0)
    cm=LinearSegmentedColormap.from_list("fold",["#EFF7F6","#62A8A4","#00534D"])
    c.text(10,201,"Mean squared",8.5,TEXT)
    c.text(10,213,"loading (fold)",8.5,TEXT)
    c.text(204,198,"PC1 across donors",8.8,INK,True,"center")
    c.text(423,198,"Additional PCs in D4",8.8,INK,True,"center")
    for i,(y,sym,label) in enumerate([(231,"E2F_TARGETS","E2F targets"),(252,"G2M_CHECKPOINT","G2M checkpoint")]):
        c.text(10,y,label,8.9,INK,True)
        for j,key in enumerate(["D1_PC1","D2_PC1","D3_PC1","D4_PC1","D4_PC2","D4_PC3","D4_PC4","D4_PC5"]):
            val=h.loc[sym,key+'_fold']
            x=(126 if j<4 else 347)+52.0*(j%4)
            if i==0:c.text(x,213,key.split('_')[int(j>=4)],8.6,TEXT,False,'center')
            c.box(x-25.2,y-9.7,50.4,19.4,cm((val-1)/17))
            c.text(x,y,f"{val:.1f}×",9,WHITE if val>=11 else INK,True,"center")
    c.text(9,276,"1× = mean squared loading across all genes used for weighting in that donor.",8.6,TEXT)
    c.line(9,288,531,288)
    vals=pd.read_csv(SRC/'Figure_1CD_precision.csv').set_index(['source','contrast'])
    for j,(source,x0,letter,title,xlim,ticks) in enumerate([
       ('D4',9,'C','D4 resting T cells  |  P@25',(-1.17,2.93),[-1,0,1,2]),
       ('ExtMean',278,'D','External KO RNA  |  P@10',(-.52,1.12),[-.5,0,.5,1])]):
        c.header(x0,305,letter,title)
        c.text(x0,325,"Discounted PCs",8.25,TEXT)
        c.text(x0+154,325,"Change in precision (pp)",8.55,TEXT,False,"center")
        c.box(x0,393,253,23,ICE)
        proj=lambda a: x0+82+127*(a-xlim[0])/(xlim[1]-xlim[0])
        c.line(proj(0),334,proj(0),419,"#78909D",.85)
        for v in ticks:
            c.line(proj(v),419,proj(v),423,"#78909D",.7)
            c.text(proj(v),431,f"{v:g}".replace("-","−"),8.4,TEXT,False,"center")
        for yy,key,lab,col,sh in [(343,'PC12-E','1–2 vs. E',NAVY,'o'),(362,'PC345-E','3–5 vs. E',RUST,'s'),
                                 (381,'G-E','1–5 vs. E',TEAL,'D'),(404.5,'G-PC12','1–5 vs. 1–2',PURPLE,'s')]:
            p=vals.loc[(source,key)]
            c.text(x0+2,yy,lab,8.9,INK,yy>400)
            c.line(proj(p.lo),yy,proj(p.hi),yy,col,1.65)
            c.dot(proj(p.delta_pp),yy,col,sh,7)
            c.text(x0+249,yy,signed(p.delta_pp),8.8,col,True,"right")
    c.text(10,446,"E, Euclidean weighting. Shaded rows isolate adding PCs 3–5 after discounting PCs 1–2.",8.5,TEXT)
    c.save(out,1,"Control geometry and its contribution to perturbation ranking",creator="PRW v48 figure revision")

def figure_three(out):
    c=Layout(449)
    p=pd.read_csv(SRC/'Figure_3ABC_candidates.csv').set_index(['target','arm'])
    counts=pd.read_csv(SRC/'Figure_3D_counts.csv').set_index("source").loc["pooled_counts"]
    targets=["STAT1","IRF9","EGR3","ZNF217"]
    c.header(8,12,"A",r"D1  |  Ranking 59 candidates for lower $\mathit{GBP1}$ expression")
    c.text(10,34,"Candidate",8.7,TEXT,True)
    c.text(99,34,"Shallow",8.6,TEXT,True,"center")
    c.text(99,46,"effect",8.6,TEXT,True,"center")
    c.text(265,30,"Fraction on PCs 1–2",9,TEXT,True,"center")
    c.dot(183,45,NAVY,"o",7)
    c.text(191,45,"Effect energy",8.4,NAVY)
    c.dot(269,45,RUST,"s",7)
    c.text(277,45,"Sampling noise",8.4,RUST)
    c.text(466,30,"Reliability weight",9,TEXT,True,"center")
    c.text(425,45,"E",8.4,TEXT,True,"center")
    c.text(508,45,"PCs 1–2",8.4,TEAL,True,"center")
    c.line(10,55,530,55)
    proj=lambda x:155+x*1090
    for k in [0,.05,.10,.15,.20]:
        c.line(proj(k),61,proj(k),141,LIGHT,.55)
        c.text(proj(k),150,f"{k*100:.0f}%",8.3,TEXT,False,"center")
    for i,t in enumerate(targets):
        y=69+21*i
        a,e=p.loc[(t,"PC12")],p.loc[(t,"E")]
        c.text(10,y,t,9.2,INK,True,fontstyle="italic")
        c.text(99,y,signed(a.raw_effect),9,TEXT,False,"center")
        c.line(proj(a.energy_share),y,proj(a.noise_share),y,"#7992A3",1.3)
        c.dot(proj(a.energy_share),y,NAVY,"o",7.8)
        c.dot(proj(a.noise_share),y,RUST,"s",7.8)
        c.text(425,y,f"{e.weight:.4f}",9,TEXT,False,"center")
        c.arrow(450,y,480,y,INK,.85)
        c.text(508,y,f"{a.weight:.4f}",9,TEAL,True,"center")
    c.line(10,164,530,164)
    c.header(8,182,"B","Candidate ranks")
    c.box(172,176,12,12,TEAL)
    c.text(189,182,"In the top 10",8.6,TEXT)
    c.header(287,182,"C","Independent RNA reference")
    c.text(10,205,"Candidate",8.3,TEXT,True)
    arms=['E','PC12','PC345','G']
    for j,(a,k) in enumerate(zip(arms,["E","PC1–2","PC3–5","PC1–5"])):
        x=94+46*j
        c.text(x,205,k,8.8,INK,True,"center")
        for i,t in enumerate(targets):
            y=227+22*i
            rank=int(p.loc[(t,a),'rank'])
            if j==0:c.text(10,y,t,9.2,INK,True,fontstyle="italic")
            c.box(x-22,y-10,44,20,TEAL if rank<=10 else ICE)
            c.text(x,y,str(rank),9.5,WHITE if rank<=10 else TEXT,True,"center")
        hits=int(p.loc[(targets[0],a),'list_hits'])
        c.text(x,319,f"{hits}/10",9.3,INK,True,"center")
    c.text(10,319,"List hits",9,INK,True)
    c.line(275,199,275,323,LIGHT,.7)
    c.text(355,201,r"$\mathit{GBP1}$ effect",8.6,TEXT,True,"center")
    c.text(355,212,r"$\Delta\log_2$(CPM + 1)",8.2,TEXT,False,"center")
    c.text(457,205,"Value",8.6,TEXT,True,"center")
    c.text(510,205,"Rank",8.6,TEXT,True,"center")
    pos=lambda a:395+a*144
    for k in [-.6,-.3,0]:
        c.line(pos(k),220,pos(k),303,"#778D9E" if k==0 else LIGHT,.9 if k==0 else .6)
        c.text(pos(k),319,f"{k:g}".replace('-','−'),8.4,TEXT,False,"center")
    gain=0.
    for i,t in enumerate(targets):
        y=227+22*i
        e=p.loc[(t,"E")]
        r=e.reference_effect
        rank=int(e.reference_rank)
        col=TEAL if rank<=10 else SLATE
        c.line(pos(r),y,pos(0),y,col,5.0)
        c.dot(pos(r),y,col,"o",7.5)
        c.text(457,y,signed(r),9,col,True,"center")
        c.text(510,y,str(rank),9,col,True,"center")
        gain+=r*((e["rank"]<=10)*1-(p.loc[(t,"G"),"rank"]<=10)*1)/10
    c.box(9,336,522,25,SEA)
    c.text(270,348.5,"PC1–5 vs. E:  2 more reference hits  |  "+signed(gain,4)+" mean directed response",8.8,TEAL,True,"center")
    c.header(8,381,"D",f"External RNA  |  All {int(counts.lists):,} query-direction lists")
    c.text(530,381,"PC1–5 vs. E",8.75,TEXT,True,"right")
    cats=[('gain','Higher P@10',TEAL),('loss','Lower P@10',RUST),
          ('turnover_same_precision','Same P@10, new members',NAVY),
          ('no_turnover','Unchanged list',SLATE)]
    x=10
    for key,label,col in cats:
        count=int(counts[key])
        span=count/counts.lists*520
        c.box(x+.5,397,span-1,21,col)
        c.text(x+span/2,407.5,str(count),9.7,WHITE,True,"center")
        x+=span
    assert abs(x-530)<1e-7
    for xx,(_,label,col) in zip([12,127,235,430],cats):
        c.box(xx,428,9,9,col)
        c.text(xx+14,432.5,label,8.2,INK)
    c.save(out,3,"Control directions and reference support for a GBP1 shortlist")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    figure_one(args.out)
    figure_three(args.out)

