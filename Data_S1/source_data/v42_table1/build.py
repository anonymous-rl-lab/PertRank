"""Print main Table 1 as CSV, or compare it with a saved CSV using --check."""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import sys


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / 'fixed_target'
SCREENS = {'HepG2', 'Jurkat', 'K562_essential', 'RPE1'}
PANELS = (
    (1, 'independent_results_audit', (20, 25, 30), 32),
    (2, 'new_target_validation/original/audit', (30,), 64),
)
BA_ARMS = (
    ('EE', 'BA_EuclA_EuclS'), ('EG', 'BA_EuclA_GeomS'),
    ('GE', 'BA_GeomA_EuclS'), ('GG', 'BA_GeomA_GeomS'),
)


def gene_precision_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['target_type'] == 'genes'
                and r['K'] == '25' and r['metric'] == 'p_at_k']


def matched_average(observations, expected_repeats):
    if set(observations) != SCREENS:
        raise ValueError('Incomplete or unexpected screens')
    expected = set(range(expected_repeats))
    for data in observations.values():
        if set(data) != expected:
            raise ValueError('Incomplete input draws')
    return fmean(fmean(observations[screen].values()) for screen in sorted(SCREENS))


def table_rows():
    for panel, folder, budgets, repeats in PANELS:
        base = SOURCES / folder
        contrasts = gene_precision_rows(base / 'paired_contrasts.csv')
        methods = gene_precision_rows(base / 'methods_and_uniform_by_source_bootstrap.csv')
        for budget in budgets:
            pilot = 8 if budget == 20 else 10
            for policy in ('BA', 'CF'):
                values = defaultdict(dict)
                for r in contrasts:
                    if (int(r['B_bar']), int(r['B1']), r['policy'], r['contrast']) != (
                            budget, pilot, policy, 'adaptive_vs_uniform_G'):
                        continue
                    screen_values = values[r['dataset']]
                    rep = int(r['repeat'])
                    if rep in screen_values:
                        raise ValueError('Duplicate input draw')
                    screen_values[rep] = float(r['value'])
                delta = matched_average(values, repeats)
                yield 'A', panel, budget, pilot, policy, 'percentage points', 100 * delta
        for code, name in BA_ARMS:
            picked = [r for r in methods if r['summary_type'] == 'method' and
                      r['name'] == name and r['B_bar'] == '30' and r['B1'] == '10']
            if (len(picked) != 4 or {r['dataset'] for r in picked} != SCREENS
                    or any(int(r['n_repeats']) != repeats for r in picked)):
                raise ValueError('Incomplete BA arm')
            yield 'B', panel, 30, 10, code, 'percent', 100 * fmean(float(r['mean']) for r in picked)


def csv_text():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['table_part', 'query_panel', 'mean_budget', 'pilot_cells', 'policy_or_arm',
                     'unit', 'value', 'display_three_decimals'])
    for *fields, value in table_rows():
        writer.writerow([*fields, f'{value:.12f}', f'{value:.3f}'])
    return out.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, help='Check a previously generated CSV.')
    args = parser.parse_args()
    result = csv_text()
    if args.check:
        if result != args.check.read_text(encoding='utf-8'):
            parser.exit(1, 'Table 1 differs from the supplied CSV.\n')
        print('Verified main Table 1 (16 values).')
    else:
        sys.stdout.write(result)
