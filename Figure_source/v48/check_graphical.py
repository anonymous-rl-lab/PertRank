"""Audit graphical-abstract values against the archived v45 figure inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / 'source_data'

def audit():
    paths = ['graphical/estimates.csv', 'figures_shared/Figure_3ABC_candidates.csv',
             'mechanism/results/swaps_by_program.csv', 'depth/reference/eight_settings.csv']
    values = pd.read_csv(ROOT / paths[0]).set_index('quantity')['value']
    candidates = pd.read_csv(ROOT / paths[1])
    swaps = pd.read_csv(ROOT / paths[2])
    depths = pd.read_csv(ROOT / paths[3])
    checks = []
    def check(key, actual, source):
        expected = float(values[key])
        actual = float(actual)
        assert np.isclose(actual, expected, rtol=1e-12, atol=1e-12), (key, actual, expected)
        checks.append(dict(quantity=key, value=expected, independently_read=actual, source=source))
    for arm, suffix in [('E', 'E'), ('G', 'G')]:
        available = candidates.arm.unique().tolist()
        actual_arm = arm if arm in available else ('PC1-5' if 'PC1-5' in available else 'PCs1-5')
        group = candidates[candidates.arm == actual_arm]
        assert len(group) == 4, (available, actual_arm)
        for _, row in group.iterrows():
            check(row.target+'_'+suffix, row['rank'], paths[1])
        assert group.list_hits.nunique() == 1
        check('hits_'+suffix, group.list_hits.iloc[0], paths[1])
    row = swaps[(swaps.benchmark == 'sci-Plex3') & (swaps.readout == 'raw') &
                (swaps.program == 'HALLMARK_INTERFERON_GAMMA_RESPONSE') & (swaps.direction == 'pooled')].iloc[0]
    for key, val in [('enter_SD', row.in_mean), ('leave_SD', row.out_mean),
                     ('seats', row.lists * 10), ('replaced', row.mass)]:
        check(key, val, paths[2])
    gain = (values['enter_SD']-values['leave_SD'])*values['replaced']/values['seats']
    assert np.isclose(gain, row.G_minus_E, atol=1e-12)
    for panel in ['P1', 'P2']:
        for label, contrast in [('raw','raw_pp'), ('euc','euc_pp'), ('geo','delta_pp')]:
            group = depths[(depths.panel == panel) & (depths.B == 30) & (depths.width == 45) & (depths.contrast == contrast)]
            assert len(group) == 1
            check(label+'_'+panel, group['mean'].iloc[0], paths[3])
    assert len(checks) == len(values) == 20
    return {'status':'PASS', 'n_values': len(checks), 'program_net_gain_SD': float(gain),
            'scope':'Display-data audit, no refitting or new biological experiment',
            'checks': checks,
            'sources':[{ 'path':'source_data/'+p, 'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in paths]}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    report = audit()
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'n_values':report['n_values'],'program_net_gain_SD':report['program_net_gain_SD']}))
