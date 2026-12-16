"""Check unchanged single-stage API against both authentic bundled fixtures."""
import argparse
import json
from pathlib import Path
import numpy as np
import pertrank as pr
from pertrank.datasets import load_example


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=Path('single_stage_fixtures.json'))
    args = ap.parse_args()
    rows = []
    for name, n, g in [('replogle', 2000, 8202), ('tcell', 52, 13390)]:
        data, provenance = load_example(name)
        assert len(data['target_ids']) == n and int(data['weight_gene_count']) == g
        result = pr.from_statistics(data, data['selected_query_ids'], top_k=10,
                                    effect_gene_subset=True, weight_gene_count=g)
        errors = {}
        for method in ['Euclidean', 'PertRank']:
            prefix = 'archived_weight_' if name == 'tcell' else 'frozen_formula_weight_'
            old = data[prefix+method]
            current = result.weights[method].to_numpy()
            np.testing.assert_allclose(current, old, atol=1e-12, rtol=0)
            errors[method] = float(np.max(np.abs(current-old)))
        assert len(result.nominations) == 180
        rows.append(dict(source=name,candidates=n,weight_genes=g,
                         max_absolute_weight_errors=errors,nomination_rows=len(result.nominations),
                         packaged_fixture_sha256=provenance['fixture']['sha256']))
    result = dict(status='PASS', version=pr.__version__, package_import=pr.__file__,
                  scope='Authentic statistics fixtures; unchanged AnnData adapter not retested',
                  results=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
