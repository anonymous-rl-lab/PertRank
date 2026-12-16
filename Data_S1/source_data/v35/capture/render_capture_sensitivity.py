#!/usr/bin/env python3
"""Render the single frozen recovery scenario from retained results only."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
import argparse
_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument("--out-dir",type=Path,default=Path('rendered'))
OUT=_parser.parse_args().out_dir
OUT.mkdir(parents=True,exist_ok=True)
SOURCES=('RPE1','K562_essential','Jurkat','HepG2')
LABELS=('RPE1','K562','Jurkat','HepG2')

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    data=read(HERE/'full/summary.csv')
    avg={r['panel']:r for r in data if r['source']=='ALL'}
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(10.3,7.2),gridspec_kw={'hspace':.58,'wspace':.42})
    fig.subplots_adjust(left=.085,right=.97,top=.88,bottom=.15)
    fig.suptitle('Original allocation remains useful with abundance-constrained random recovery',x=.085,ha='left',fontsize=13,fontweight='bold',y=.98)
    fig.text(.085,.925,'One fixed sensitivity scenario | 10-cell pilot | 30 recovered cells per candidate on average',fontsize=9,color='#566678')
    ax=axes[0,0]
    abundance=[];summary_rows=[]
    for source in SOURCES:
        rows=read(HERE/'metadata'/f'{source}_capture_counts.csv')
        x=np.array([int(r['original_observed_cells']) for r in rows if r['in_frozen_candidate_pool']=='True'])
        abundance.append(x)
        summary_rows.append({'source':source,'candidate_count':len(x),'observed_min':x.min(),'observed_median':np.median(x),'observed_max':x.max(),'log_count_sd':np.log(x).std()})
    bp=ax.boxplot(abundance,tick_labels=LABELS,patch_artist=True,showfliers=True,flierprops={'markersize':2,'alpha':.35},medianprops={'color':'#173a5e','linewidth':1.6})
    for patch in bp['boxes']:patch.set(facecolor='#d8e7f3',edgecolor='#6389a9')
    ax.set_yscale('log');ax.set_ylabel('Original observed cells per candidate');ax.set_title('A  Measured recovery abundance',loc='left',fontweight='bold')
    ax.tick_params(axis='x',rotation=0);ax.grid(axis='y',alpha=.15)
    ax=axes[0,1]
    sd=[]
    for source in SOURCES:
        rows=read(HERE/'full'/f'P1_{source}'/'allocation_diagnostics.csv')+read(HERE/'full'/f'P2_{source}'/'allocation_diagnostics.csv')
        a=[float(r['sd_active_increment']) for r in rows if r['allocation']=='BA_G']
        sd.append(np.mean(a))
    ax.bar(LABELS,sd,color='#6d9cba',width=.6)
    ax.set_ylabel('SD of additional recovered cells\namong selected candidates');ax.set_title('B  Exact individual quotas are relaxed',loc='left',fontweight='bold')
    ax.set_ylim(0,max(sd)*1.3)
    for i,v in enumerate(sd):ax.text(i,v+.2,f'{v:.2f}',ha='center',fontsize=9)
    ax.text(.01,.97,'Same total recovered-cell budget in every arm',transform=ax.transAxes,va='top',fontsize=8,color='#566678')
    ax.grid(axis='y',alpha=.15)
    for ax,metric,title in [(axes[1,0],'workflow_pp','C  Selected pool versus all-candidate recovery'),(axes[1,1],'geometry_pp','D  Matched geometry contribution (GG − EE)')]:
        ax.set_title(title,loc='left',fontweight='bold')
        for i,pid in enumerate(('P1','P2')):
            r=avg[pid];x=float(r[metric]);lo=float(r[metric+'_lower95']);hi=float(r[metric+'_upper95'])
            ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color='#17669b',capsize=3,label='Random recovery, conditional 95% interval' if i==0 else None)
            if metric=='workflow_pp':base=float(r['ideal_workflow_pp'])
            else:
                rr=read(HERE/'full/all_repeats.csv')
                base=np.mean([100*(float(t['ideal_GG_p25'])-float(t['ideal_EE_p25'])) for t in rr if t['panel']==pid])
            ax.scatter(base,i+.16,marker='s',facecolors='none',edgecolors='#7e8892',s=35,label='Exact per-candidate quotas, point estimate' if i==0 else None)
            ax.text(hi+.025 if metric=='workflow_pp' else hi+.008,i,f'{x:.3f}',va='center',fontsize=9,color='#174967')
        ax.set_yticks([0,1],['Panel 1','Panel 2']);ax.set_ylim(-.45,1.6);ax.axvline(0,color='#b2b9c2',lw=.7)
        ax.set_xlabel('Change in P@25 (percentage points)');ax.grid(axis='x',alpha=.15)
    axes[1,0].set_xlim(2.2,3.3);axes[1,1].set_xlim(0,.43)
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.08,.058),frameon=False,ncol=2,fontsize=8)
    fig.text(.085,.022,'Recovery rates use original observed counts; responses come from the same finite cell pools. No new culture, batch correction or cost experiment.',fontsize=8,color='#566678')
    fig.savefig(OUT/'Supplementary_Figure_10.pdf')
    fig.savefig(OUT/'Supplementary_Figure_10.png',dpi=160)
    with (OUT/'abundance_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tuple(summary_rows[0]));w.writeheader();w.writerows(summary_rows)

if __name__=='__main__':main()
