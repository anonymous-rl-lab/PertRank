"""Query permutations stratified by per-source coverage and annotation degrees."""
from collections import defaultdict
import numpy as np
import pandas as pd

def main(src, out, d4, extdata, cc):
    a = pd.read_csv(src / 'locked_regulatory_complex_priors.csv.gz')
    a = a[a.in_collectri + a.in_dorothea_abc + a.in_trrust_v2 > 0]
    c = pd.read_csv(src / 'human_tcell_chipseq_priors.csv.gz')

    def pairs(table):
        return {(i, j) for i, j in zip(table.candidate_symbol, table.query_symbol) if i not in cc}
    tf, chip = (pairs(a), pairs(c))
    historical = np.load(src / 'screen_selection_changes.npz')
    stats, contributions = ([], [])

    def top(x, m, K):
        s = np.where(m, -np.inf, x)
        c = np.partition(s, -K, axis=2)[:, :, -K, None]
        return (s > c) + (s == c) * ((K - (s > c).sum(2)) / (s == c).sum(2))[:, :, None]
    rng = np.random.default_rng(20261215)
    dat = {}
    for p in ['rest', 'stim', 'D1', 'D2', 'D3', 'gs1', 'gs2', 'gs3']:
        ext = p.startswith('D')
        gs = p.startswith('gs')
        if gs:

            def gs_field(field):
                return historical[p + '_' + field]
            t = gs_field('target')
            q = gs_field('query')
            m = gs_field('own')
            d = np.zeros((2, 5, len(q), len(t)))
            d.ravel()[gs_field('index')] = gs_field('delta')
            np.testing.assert_allclose(d.sum(-1), 0, atol=1e-10)
            dat[p] = (d, q, t, 25, 5, m, None)
            continue
        b = extdata if ext else d4
        g = lambda name: b[p + '_' + name]
        t, q = (g('target_symbols').astype(str), g('query_symbols').astype(str))
        x = g('raw_effect')[None] if ext else g('effect')
        m = g('own_mask')
        mask = m
        K = 10 if ext else 25
        d = np.stack([top(x * sg * np.atleast_2d(g('wG'))[:, None, :], mask, K) - top(x * sg * np.atleast_2d(g('wE'))[:, None, :], mask, K) for sg in (1, -1)])
        ref = None if gs else g('reference_membership').reshape(2, 1, len(q), len(t))
        dat[p] = (d, q, t, K, x.shape[0], m, ref)
    for stream in ['joint', 'individual', 'degree5000']:
        rng = np.random.default_rng(20261215)
        B = 5000 if stream == 'degree5000' else 20000
        if stream == 'degree5000':
            panels = [('rest',), ('stim',), ('rest','stim'), ('D1','D2','D3')]
            methods = [('tf_all',set(zip(a.candidate_symbol,a.query_symbol))),
                       ('tf',tf),('chip',chip),('both',tf|chip),('chip_new',chip-tf)]
        elif stream == 'joint':
            panels = [('rest', 'stim'), ('D1', 'D2', 'D3'), ('gs1', 'gs2', 'gs3', 'rest', 'stim')]
            methods = [('tf', tf), ('both', tf | chip), ('chip', chip), ('chip_new', chip - tf)]
        else:
            panels = [('stim',), ('rest', 'stim')]
            methods = [('tf', tf), ('both', tf | chip), ('both_minus_MYB', {x for x in tf | chip if x[0] != 'MYB'})]
        for name, edges in methods:
            for panel in panels:
                if stream == "degree5000":
                    rng=np.random.default_rng(20261215)
                if name != 'tf' and len(panel) == 5:
                    continue
                sums = {}
                for p in panel:
                    d, q, t, K, R, m, r = dat[p]
                    D = d.sum((0, 1))
                    u = np.array([[(j, i) in edges for j in t] for i in q])
                    assert len(q) == len(set(q))
                    a1 = (d.clip(min=0) * u).sum((0, 1))
                    a2 = ((-d).clip(min=0) * u).sum((0, 1))
                    if stream == 'joint' and len(panel) in [2, 3]:
                        for col in np.where(u.any(axis=0))[0]:
                            contributions.append([stream, name, p, t[col], int(u[:, col].sum()), a1[:, col].sum(), a2[:, col].sum(), a1[:, col].sum() - a2[:, col].sum()])
                    sums[p] = (D, u, q, t, K, R, m)
                fixed = set().union(*[set(co[2][co[6].any(1)]) for co in sums.values()])
                syms = sorted(set().union(*[set(x[2]) for x in sums.values()]))
                maps = {p: {k: i for i, k in enumerate(co[2])} for p, co in sums.items()}
                gr = defaultdict(list)
                for i, k in enumerate(syms):
                    tag = tuple((-1 if k not in maps[p] else int(co[1][maps[p][k]].sum()) for p, co in sums.items()))
                    gr[k if k in fixed else tag].append(i)
                ix = np.tile(np.arange(len(syms), dtype=np.int32), (B, 1))
                for gg in gr.values():
                    if len(gg) > 1:
                        ix[:, gg] = rng.permuted(ix[:, gg], axis=1)
                tot = 0
                obs = 0
                for p, (D, u, q, t, K, R, m) in sums.items():
                    i, j = np.where(u)
                    v = np.array([maps[p].get(k, -1) for k in syms])
                    ids = np.array([syms.index(k) for k in q])[i]
                    trial = D[v[ix[:, ids]], j].sum(1)
                    y = D[u].sum()
                    scale = 100 / (2 * R * len(q) * K)
                    tot = tot + trial * scale / len(panel)
                    obs = obs + y * scale / len(panel)

                    def report(state, h, w):
                        m = w.mean()
                        p2 = (1 + (abs(w - m) >= abs(h - m) - 1e-10).sum()) / (B + 1)
                        stats.append([stream, name, '+'.join(panel), state, h, m, h - m, *np.quantile(w, [0.025, 0.975]), p2])
                    report(p, y * scale, trial * scale)
                if len(panel) > 1:
                    report('Combined', obs, tot)
    observed = pd.DataFrame(stats, columns=['stream', 'prior', 'panel', 'source', 'observed_pp', 'null_mean_pp', 'excess_pp', 'null_low', 'null_high', 'p_two_sided'])
    archived = pd.read_csv(src.parent/'reference/degree_preserving_query_null.csv')
    replay = observed[observed.stream=='degree5000']
    for field in ['observed_pp','null_mean_pp','p_two_sided']:
        np.testing.assert_allclose(replay[field],archived[field],atol=1e-10,rtol=0)
    observed.to_csv(out/'degree_null.csv',index=False)
    pd.DataFrame(contributions, columns=['stream', 'prior', 'source', 'candidate', 'edges', 'in', 'out', 'net']).to_csv(out / 'prior_candidates.csv', index=False)
    return (tf, chip)
