"""Render the program figure from the measurement and matched-comparison ledgers."""
from pathlib import Path
import sys, json
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
p=root/'programs'
m=root/'mechanism/results'
g=pd.read_csv(m/'all_lists.csv')
d3=pd.read_csv(p/'d3_tables/interaction/program_interactions.csv').set_index('program')
ext=json.loads((p/'external_summary.json').read_text())['contrasts']
names=list(d3.index)
assert [n.split('_')[1] for n in names]==['INTERFERON','TNFA','IL2','E2F','G2M','OXIDATIVE']
assert len(g)==216
sea,clay,navy,ink,grey,light,edge='#00796F','#B04D26','#214979','#142F46','#466076','#E6F4F1','#D3E0E3'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                     **{'axes.spines.'+side:False for side in ['top','bottom','right','left']},
                     'xtick.major.size':0,'ytick.major.size':0,'xtick.color':grey,'ytick.color':ink})
fig=plt.figure(figsize=(8.25,8.45))
def text(x,y,s,sz=9,c=ink,b=False,ha='left'):
    fig.text(x,y,s,fontsize=sz,ha=ha,va='center',color=c,weight='bold' if b else 'normal')
def band(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y-h/2),w,h,color=c,lw=0,transform=fig.transFigure,zorder=-1))
def pm(x,k=4):return f'{x:+.{k}f}'.replace('-','−')
def head(x,y,key,t):
    text(x,y,key,13,ink,True)
    text(x+.038,y,t,10.2,ink,True)
head(.015,.975,'A','Response of selected compounds in the held-out culture')
arms=pd.read_csv(p/'external_method_scores.csv').set_index('arm')
text(.025,.919,'sci-Plex3',10,navy,True)
text(.025,.883,'3 cell lines × 2 culture orders',9)
text(.025,.851,'6 programs × 2 directions',9)
text(.025,.819,'10 compounds per list',9)
for x,st in zip([.38,.577,.735,.903],['Readout','No weight','Euclidean','Geometry']):
    text(x,.922,st,9,ink,True,'center')
for y,r,k in [(.877,'Raw','raw'),(.829,'ASH','ash')]:
    band(.317,y,.663,.043,'#F1F5F7')
    text(.38,y,r,9.4,ink,True,'center')
    for x,t in zip([.577,.735,.903],['one','w0','wM']):
        val=arms.loc[k+'_'+t,'utility']
        if t=='wM':band(x-.076,y,.152,.043,light)
        text(x,y,f'{val:.5f}',9.6,sea if t=='wM' else ink,True,'center')
band(.018,.782,.964,.0016,edge)
head(.015,.750,'B','D3  |  T cells')
head(.575,.750,'C','sci-Plex3  |  Compounds')
text(.287,.750,'●  Raw',9,sea,True);text(.407,.750,'◆  ASH',9,clay,True)
for x,name in [(.197,'D3'),(.612,'sci-Plex3')]:
    a=fig.add_axes([x,.478,.355,.246])
    a.set_xlim(-.068,.104);a.set_ylim(-.55,5.55)
    a.axhspan(4.5,5.5,color=light);a.axvline(0,color='#889FAC',lw=.8)
    a.set_yticks(range(5,-1,-1),['IFN-γ response','TNF–NF-κB','IL2–STAT5','E2F targets','G2M checkpoint','OXPHOS'] if name=='D3' else [],fontsize=9)
    a.set_xticks([-.05,0,.05,.10],['−0.05','0','0.05','0.10'],fontsize=8.8)
    for pos,pr in zip(range(5,-1,-1),names):
        for key,off,col,mk in [('raw',.153,sea,'o'),('ASH',-.153,clay,'D')]:
            if name=='D3':
                k=key.lower()
                mu,lo,hi=d3.loc[pr,[k+'_geometry',k+'_ci_low',k+'_ci_high']]
            else:
                rec=ext['geometry_on_'+key+'_readout']['utility']['by_program'][pr]
                assert rec['conditional_interval_level']==.95
                mu=rec['estimate'];lo,hi=rec['conditional_interval']
            u=g[(g.benchmark==name)&(g.program==pr)&(g.readout==key)]['G_minus_E'].mean()
            assert abs(mu-u)<1e-12
            a.plot([lo,hi],[pos+off]*2,color=col,lw=1.35)
            a.plot(mu,pos+off,marker=mk,ms=5.2,color=col,mec='white',mew=.45)
text(.575,.429,'Geometry − Euclidean at a fixed readout (control SD)',9.4,ink,False,'center')
band(.018,.402,.964,.0016,edge)
head(.015,.372,'D','IFN-γ by requested direction')
head(.507,.372,'E','All programs: list replacements')
for x,title in zip([.065,.220,.344,.442],['Screen','Query','Raw','ASH']):
    text(x,.326,title,8.7,ink,True,'center')
for x,title in zip([.563,.707,.807,.925],['Screen','Readout','Seats','In − out']):
    text(x,.326,title,8.7,ink,True,'center')
v=pd.read_csv(root/'decision_study/checks/results/readout_swaps.csv')
for i in range(4):
    bench=['D3','sci-Plex3'][i//2]
    di=['up','down'][i%2]
    y=.283-.0425*i
    band(.018,y,.466,.041,light if i>1 else '#F1F5F7')
    band(.508,y,.473,.041,light if i>1 else '#F1F5F7')
    text(.026,y,bench,8.5)
    text(.220,y,'Increase' if di=='up' else 'Decrease',8.4,ink,False,'center')
    for col,readout,x in [(sea,'raw',.344),(clay,'ASH',.442)]:
        value=g[(g.benchmark==bench)&(g.program==names[0])&(g.direction==di)&(g.readout==readout)].G_minus_E.mean()
        text(x,y,pm(value),8.5,col,True,'center')
    rr=['raw','ash'][i%2]
    sub=v[(v.task==bench)&(v.readout==rr)].iloc[0]
    text(.516,y,bench,8.5)
    text(.707,y,['Raw','ASH'][i%2],8.5,[sea,clay][i%2],True,'center')
    text(.807,y,f'{sub.mean_replaced_slots:.2f}',8.5,ink,False,'center')
    text(.925,y,pm(sub.pooled_in_minus_out),8.5,ink,True,'center')
iv=pd.read_csv(m/'swaps_by_program.csv')
q=iv[(iv.program==names[0])&(iv.benchmark=='sci-Plex3')&(iv.readout=='raw')&(iv.direction=='pooled')].iloc[0]
assert q.mass==24 and abs((q.in_mean-q.out_mean)*q.per_list/10-q.G_minus_E)<1e-11
text(.023,.093,'IFN-γ in sci-Plex3  /  Raw readout',9,navy,True)
text(.023,.052,f'{q.per_list:.0f} of 10 places × [{pm(q.in_mean,5)} − ({pm(q.out_mean,5)})] = {pm(q.G_minus_E,5)} SD',9.4,navy,True)
fig.savefig(out/'Figure_4.pdf',metadata={'CreationDate':None,'Creator':'PertRank'})

