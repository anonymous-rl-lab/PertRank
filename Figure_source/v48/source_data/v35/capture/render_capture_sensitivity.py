#!/usr/bin/env python3
"""Render Figure S10 at publication width from the frozen recovery results.

The renderer only reads archived CSVs. No simulation, fitting or resampling is
performed. Input hashes and exact displayed estimates are exported beside the
PDF, SVG and PNG. Run: python render_capture_sensitivity.py --out-dir OUTPUT
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator

HERE = Path(__file__).resolve().parent
SOURCES = ('RPE1', 'K562_essential', 'Jurkat', 'HepG2')
LABELS = ('RPE1', 'K562', 'Jurkat', 'HepG2')
INK, SUB, NAVY, TEAL = '#173247', '#526A7C', '#28527A', '#007F7B'
GREY, EDGE, PALE = '#788B9C', '#D4E0E7', '#F1F5F8'
INPUTS = set()
W, H = 504, 470


def read(path):
    INPUTS.add(path)
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    data = read(HERE/'full/summary.csv')
    avg = {r['panel']: r for r in data if r['source'] == 'ALL'}
    assert set(avg) == {'P1', 'P2'}
    for pid in avg:
        by_source = [r for r in data if r['panel'] == pid and r['source'] in SOURCES]
        assert len(by_source) == 4
        for key in ('workflow_pp','geometry_pp','ideal_workflow_pp'):
            np.testing.assert_allclose(np.mean([float(r[key]) for r in by_source]), float(avg[pid][key]), rtol=1e-12, atol=1e-12)
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':8.5,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
        'svg.hashsalt':'PRW-v46', 'text.color':INK,
        'axes.labelcolor':INK, 'xtick.color':SUB, 'ytick.color':SUB,
        'axes.edgecolor':'#9EB1BF', 'axes.linewidth':.65,
        'axes.spines.top':False, 'axes.spines.right':False,
        'savefig.facecolor':'white', 'axes.unicode_minus':True,
    })
    fig = plt.figure(figsize=(W/72, H/72), facecolor='white')
    overlay = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0)); overlay.axis('off')
    def text(x,y,s,sz=8.5,color=INK,bold=False,ha='left'):
        return overlay.text(x,y,s,fontsize=sz,color=color,weight='bold' if bold else 'normal',ha=ha,va='center')
    def panel(x,y,key,title):
        text(x,y,key,12.2,bold=True);text(x+18,y,title,10.0,bold=True)
    def axes(x,y,w,h):
        return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    text(8,15,'Recipient selection under variable cell recovery',11.1,bold=True)
    text(8,34,'One fixed scenario  |  10-cell pilot  |  Mean budget: 30 cells per candidate',8.5,SUB)
    overlay.plot([8,496],[46,46],c=EDGE,lw=.7)
    panel(8,61,'A','Observed candidate abundance')
    panel(266,61,'B','Variation in realized additions')
    ax_a = axes(57,83,184,140)
    ax_b = axes(318,83,170,140)
    abundance = []
    summary_rows = []
    for source in SOURCES:
        rows = read(HERE/'metadata'/f'{source}_capture_counts.csv')
        x = np.array([int(r['original_observed_cells']) for r in rows if r['in_frozen_candidate_pool']=='True'])
        assert len(x) > 0 and (x > 0).all()
        abundance.append(x)
        q1, median, q3 = np.percentile(x,[25,50,75])
        summary_rows.append(dict(source=source,candidate_count=len(x),observed_min=int(x.min()),observed_q1=q1,
                                 observed_median=median,observed_q3=q3,observed_max=int(x.max()),log_count_sd=np.log(x).std()))
    bp = ax_a.boxplot(abundance,tick_labels=LABELS,patch_artist=True,showfliers=True,
                      widths=.52,flierprops=dict(markersize=1.8,markeredgewidth=0,alpha=.45,markerfacecolor=GREY),
                      medianprops=dict(color=NAVY,linewidth=1.3),
                      whiskerprops=dict(color=GREY,linewidth=.75),
                      capprops=dict(color=GREY,linewidth=.75))
    for patch in bp['boxes']:
        patch.set(facecolor='#E2EBF1',edgecolor=NAVY,linewidth=.8)
    ax_a.set_yscale('log')
    ax_a.set_ylim(90,4700)
    ax_a.yaxis.set_major_locator(FixedLocator([100,1000]))
    ax_a.set_yticklabels(['100','1,000'])
    ax_a.yaxis.set_minor_locator(LogLocator(base=10,subs=(2,5)))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_ylabel('Observed cells per candidate\n(log scale)',fontsize=8.5,labelpad=5)
    ax_a.tick_params(axis='both',length=2.5,labelsize=8.3,pad=3)
    ax_a.grid(axis='y',which='major',color=EDGE,linewidth=.6)
    ax_a.set_axisbelow(True)
    sd = []
    for source in SOURCES:
        rows = read(HERE/'full'/f'P1_{source}'/'allocation_diagnostics.csv') + read(HERE/'full'/f'P2_{source}'/'allocation_diagnostics.csv')
        observed = [float(r['sd_active_increment']) for r in rows if r['allocation']=='BA_G']
        assert observed
        sd.append(float(np.mean(observed)))
    ax_b.bar(LABELS,sd,color=NAVY,width=.57,zorder=3)
    ax_b.set_ylabel('SD of recovered additions\namong selected candidates',fontsize=8.5,labelpad=6)
    ax_b.set_ylim(0,11.5)
    ax_b.set_yticks([0,2,4,6,8,10])
    ax_b.tick_params(axis='both',length=2.5,labelsize=8.3,pad=3)
    for i,value in enumerate(sd):
        ax_b.text(i,value+.28,f'{value:.2f}',ha='center',va='bottom',fontsize=8.5,color=INK)
    ax_b.grid(axis='y',color=EDGE,linewidth=.6,zorder=0)
    text(8,245,'All arms retain the same total recovered-cell budget.',8.3,SUB)
    overlay.plot([8,496],[257,257],c=EDGE,lw=.7)
    panel(8,273,'C','Selected pool versus full pool')
    panel(266,273,'D','Matched geometry gain')
    text(26,291,'BA-GG − all-candidate recovery G',8.3,SUB)
    text(284,291,'GG − EE, same recovery law',8.3,SUB)
    ax_c = axes(58,309,183,90)
    ax_d = axes(320,309,168,90)
    repeats = read(HERE/'full/all_repeats.csv')
    plotted = []
    for ax,metric,limits,ticks in ((ax_c,'workflow_pp',(2.2,3.35),[2.2,2.4,2.6,2.8,3.0,3.2]),
                                  (ax_d,'geometry_pp',(-.025,.47),[0,.1,.2,.3,.4])):
        for i,pid in enumerate(('P1','P2')):
            y = 1-i
            row = avg[pid]
            value,low,high = (float(row[key]) for key in (metric,metric+'_lower95',metric+'_upper95'))
            assert low <= value <= high
            color,marker = (NAVY,'o') if pid=='P1' else (TEAL,'D')
            ax.errorbar(value,y-.06,xerr=[[value-low],[high-value]],fmt=marker,color=color,
                        markersize=4.6,markeredgecolor='white',markeredgewidth=.45,capsize=2.3,capthick=.75,elinewidth=1.0,zorder=4)
            if metric=='workflow_pp':
                baseline=float(row['ideal_workflow_pp'])
            else:
                baseline=float(np.mean([100*(float(t['ideal_GG_p25'])-float(t['ideal_EE_p25'])) for t in repeats if t['panel']==pid]))
            ax.scatter(baseline,y+.16,marker='s',facecolors='white',edgecolors=GREY,s=21,linewidth=.75,zorder=4)
            ax.text(high+(.04 if metric=='workflow_pp' else .016),y-.06,f'{value:.4f}',va='center',fontsize=8.3,color=color)
            plotted.append(dict(panel=pid,metric=metric,estimate=value,lower=low,upper=high,exact_quota=baseline,unit='P@25 percentage points'))
        ax.set_yticks([1,0],['Panel 1','Panel 2'])
        ax.set_ylim(-.42,1.48)
        ax.set_xlim(*limits);ax.set_xticks(ticks)
        ax.tick_params(axis='both',length=2.5,labelsize=8.3,pad=3)
        ax.set_xlabel('Change in P@25 (pp)',fontsize=8.5,labelpad=4)
        ax.grid(axis='x',color=EDGE,linewidth=.6)
        ax.set_axisbelow(True)
        if metric=='geometry_pp':ax.axvline(0,color='#9EB1BF',lw=.8)
        for tick,color in zip(ax.get_yticklabels(),(NAVY,TEAL)):tick.set_color(color)
    # Keep the key short enough to read at its actual 177.8-mm width.
    overlay.plot([14],[436],marker='o',ms=4.7,color=NAVY,lw=0)
    overlay.plot([24],[436],marker='D',ms=4.7,color=TEAL,lw=0)
    text(35,436,'Random recovery: conditional 95% interval',8.2,SUB)
    overlay.plot([298],[436],marker='s',ms=4.7,mfc='white',mec=GREY,mew=.8,lw=0)
    text(309,436,'Exact quotas: point estimate',8.2,SUB)
    text(8,457,'Recovery rates use observed counts; responses share the same finite cell pools.',8.0,SUB)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        for t in list(ax.texts)+([ax.xaxis.label,ax.yaxis.label]+ax.get_xticklabels()+ax.get_yticklabels() if ax.axison else []):
            if not t.get_visible() or not t.get_text():continue
            box=t.get_window_extent(renderer)
            assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=fig.bbox.width+.5 and box.y1<=fig.bbox.height+.5, (t.get_text(),box)
    stem=out/'Supplementary_Figure_10'
    fig.savefig(stem.with_suffix('.pdf'),metadata={'Title':'Recipient selection under variable cell recovery','Creator':'PRW v46 figure refinement','CreationDate':None,'ModDate':None})
    fig.savefig(stem.with_suffix('.svg'),metadata={'Date':None})
    fig.savefig(stem.with_suffix('.png'),dpi=200)
    plt.close(fig)
    for name,rows in [('abundance_summary.csv',summary_rows),('S10_plot_values.csv',plotted),
                      ('S10_recovery_sd.csv',[dict(source=s,mean_sd=v) for s,v in zip(SOURCES,sd)])]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    root=HERE.parents[1]
    with (out/'S10_inputs.json').open('w') as f:
        json.dump([dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(INPUTS)],f,indent=2)
    print(stem.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,required=True)
    main(parser.parse_args().out_dir)
