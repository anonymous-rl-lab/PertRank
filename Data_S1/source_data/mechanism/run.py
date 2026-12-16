#!/usr/bin/env python3
"""Offline mechanism replay from fixed summary statistics and predictions."""
from pathlib import Path
import argparse
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import axes
import joint
import programs
import prior

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
DATA = HERE.parent
NATIVE = DATA / "v35/native_baselines/native_preparation/native_rvalues/data"
HALLMARK = DATA / "fixed_target/data_prep/h.all.v2026.2.Hs.symbols.gmt"


def get_frozen():
    """Reassemble the aligned D4 and external RNA panels, without storing two copies."""
    with np.load(INPUT / 'symbols_and_weights.npz') as extra:
        d4, ext = {}, {}
        for cohort, f in [('rest', 'D4_Rest'), ('stim', 'D4_Stim8hr'), *[
            (x, 'External_'+x+'_Rest') for x in ('D1','D2','D3')]]:
            k = cohort + '_'
            src = ext if cohort.startswith('D') else d4
            within = src is d4
            with np.load(NATIVE/'inputs'/(f+'.npz')) as a, np.load(NATIVE/'evaluation'/(f+'.npz')) as y:
                src[k+'own_mask'] = a['own_mask']
                src[k+'query_ids'] = a['query_ids']
                src[k+'raw_effect' if not within else k+'effect'] = a['effect'].squeeze()
                src[k+'query_symbols'] = extra[k+'query_symbols']
                for key in ['bootstrap_weights','reference_membership']:
                    src[k+key] = y[key]
                if within:
                    for key in ['wE','wG','target_symbols']:
                        src[k+key] = extra[k+key]
                else:
                    with np.load(DATA/'v35/biology/inputs'/(cohort+'_predictions_locked.npz')) as b:
                        for key in ['query_ids','target_ids','own_mask']:
                            np.testing.assert_array_equal(b[key],a[key])
                        np.testing.assert_array_equal(b['raw_effect'],src[k+'raw_effect'])
                        for key,name in [('target_symbols','target_symbols'),('wE','w0y'),('wG','W1')]:
                            src[k+key] = b[name]
                assert src[k+'own_mask'].shape == (len(src[k+'query_symbols']),len(src[k+'target_symbols']))
    return d4, ext


def hallmark(out):
    sets = {}
    with HALLMARK.open(encoding='utf-8') as handle:
        for line in handle:
            name, _, *syms = line.rstrip().split('\t')
            sets[name.removeprefix('HALLMARK_')] = set(syms)
    m = np.load(INPUT / 'module4_control_spectra_and_loadings.npz')
    def fold(symbols, loadings, members):
        keep = np.isin(symbols, sorted(members))
        return np.mean(loadings[keep]**2) * len(symbols)
    rows = []
    for name in ['E2F_TARGETS', 'G2M_CHECKPOINT', 'MYC_TARGETS_V1', 'MYC_TARGETS_V2',
                 'MITOTIC_SPINDLE', 'MTORC1_SIGNALING', 'OXIDATIVE_PHOSPHORYLATION',
                 'ALLOGRAFT_REJECTION', 'IL2_STAT5_SIGNALING', 'IL6_JAK_STAT3_SIGNALING',
                 'INTERFERON_GAMMA_RESPONSE', 'TNFA_SIGNALING_VIA_NFKB']:
        means = {'hallmark':name}
        for pc in range(5):
            means[f'D4_PC{pc+1}_fold'] = fold(m['D4_symbols'],m['D4_U'][:,pc],sets[name])
        for source in ['D1','D2','D3']:
            means[source+'_PC1_fold'] = fold(m[source+'_symbols'],m[source+'_U1'],sets[name])
        rows.append(means)
    pd.DataFrame(rows).to_csv(out/'module4_hallmark_pc_loadings.csv', index=False)
    exclude = set().union(*(sets[x] for x in
        ('E2F_TARGETS','G2M_CHECKPOINT','P53_PATHWAY','MYC_TARGETS_V1','MITOTIC_SPINDLE')))
    assert len(exclude) == 826
    return exclude


def compare(out):
    entries = {}
    for f in sorted((HERE / 'results').glob('*.csv')):
        original = pd.read_csv(f)
        current = pd.read_csv(out/f.name)
        pd.testing.assert_frame_equal(current,original,check_dtype=False,atol=1e-10,rtol=1e-10)
        entries[f.name]=len(original)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    out = parser.parse_args().out.resolve()
    if not __debug__ or out.is_relative_to(HERE) or (out.exists() and any(out.iterdir())):
        raise SystemExit('Use Python without -O and an empty external output directory.')
    out.mkdir(parents=True,exist_ok=True)
    d4, ext = get_frozen()
    exclude = hallmark(out)
    axes.main(INPUT, out, d4, ext, NATIVE/'inputs/D4_Rest.npz')
    tf, chip = prior.main(INPUT, out, d4, ext, exclude)
    joint.main(INPUT, out, d4, ext, tf, chip)
    programs.main(INPUT, out, DATA/'programs')
    receipt = {
        'status':'PASS',
        'scope':'Fixed predictions and archived statistics. No refitting or new biological samples.',
        'reference_files_not_regenerated': sorted(p.name for p in (HERE/'reference').iterdir()),
        'recomputed_and_matched_rows': compare(out),
        'not_recomputed':['Upstream data preparation or fitting','ChEA database downloads and provenance matching',
            'Reference-cell interval construction for program utilities','Candidate-label randomization archive',
            'Auxiliary reference summaries: see README.'],
        'degree_preserving_permutations':[5000,20000],
        'pointwise_query_block_draws_D4':2000,
        'D4_seed':2026,
        'program_lists_by_readout':216,
        'external_six_arm_utility_values':432,
    }
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('PASS: control directions, rankings, regulatory labels, program contrasts and gate probes.')


if __name__ == '__main__':
    main()
