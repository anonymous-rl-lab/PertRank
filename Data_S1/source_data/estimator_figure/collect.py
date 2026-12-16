"""Rebuild the plotting ledger from the adjacent Data S1 sources; no fitting."""
from pathlib import Path
import csv
import numpy as np
base=Path(__file__).resolve().parent
data=base.parent
def read(name):
    with (data/name).open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))
rows=[]
def append(panel,item,code,x,lo,hi,source):
    rows.append((panel,item,code,'P@25' if panel=='B' else ('delta_P@25' if panel=='A' else 'delta_P@10'),x,lo,hi,source))
for d in read('single_stage_plot_values.csv'):
    if d['panel'] not in ('2a','2b','2c','2d'): continue
    p=d['panel'][1].upper()
    task,code=(d['name'].split(' ',1) if p in 'CD' else (d['name'],''))
    append(p,task,code,d['estimate'],d['lower'],d['upper'],d['source'])
for d in read('figures/panel_transfer.csv'):
    if d['quantity']=='PertRank-Euclidean' and d['units']=='delta_P25':
        append('A','D3 panel','',d['point'],d['lower_95'],d['upper_95'],'figures/panel_transfer.csv')
for d in read('figures/external_rna_contrasts.csv'):
    if d['contrast']=='FR_x_PertRank_minus_FR_x_Euclidean' and d['source'].endswith('_Rest'):
        append('D',d['source'].split('_')[0],'Geometry at FR rank 300',d['delta_P10'],d['lower_95'],d['upper_95'],'figures/external_rna_contrasts.csv')
for state,title in [('Rest','Rest'),('Stim8hr','Stimulated')]:
    name=f'v35/native_baselines/rvalues_comparison/D4_{state}_scores.npz'
    with np.load(data/name) as A:
        methods=A['method_names'].tolist()
        P=A['scores']
        assert P.shape==(5,len(methods),300)
        differences=(P[:,methods.index('PertRank')]-P[:,methods.index('Euclidean')]).mean(1)
    for i,x in enumerate(differences,1):
        append('A',title,'Input '+str(i),float(x),'','',name)
assert len(rows)==42
with (base/'values.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['panel','item','comparison_or_input','metric','estimate','lower95','upper95','upstream_source'])
    w.writerows(rows)

