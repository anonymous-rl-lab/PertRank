"""Effect of fixed axis subsets on precision, including conditional contrasts."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr

def main(inp, out, d, e, d4_table):
    s = np.load(inp / 'module1_surgical_axis_moments.npz')

    def top(x, k):
        cut = np.partition(x, -k, axis=-1)[..., -k, None]
        m = x == cut
        a = x > cut
        return a + (k - a.sum(-1, keepdims=True)) / m.sum(-1, keepdims=True) * m
    results = {}
    doses = []
    responses = []
    for src in ['D4', 'D1', 'D2', 'D3']:
        if src == 'D4':
            m, nu, pm, pv, lam, g, n, bt = [s['D4_' + z] for z in 'aE nuE pe pv lam g nc beta'.split()]
            m, nu = (m.T, nu.T)
            pm, pv = (pm.transpose(1, 0, 2), pv.transpose(1, 0, 2))
            x, mask, y, b, w0, w5 = [d['rest_' + z] for z in 'effect own_mask reference_membership bootstrap_weights wE wG'.split()]
            k = 25
        else:
            m, nu, pm, pv, lam, g, n, bt = [s['Ext_' + src + '_' + z] for z in 'm2 nu0 pm pv lam G nc beta'.split()]
            names = s['Ext_' + src + '_target_symbols'].tolist()
            ids = [names.index(z) for z in e[src + '_target_symbols']]
            m, nu, pm, pv = [z[ids][None] for z in (m, nu, pm, pv)]
            x, mask, y, b, w0, w5 = [e[src + '_' + z] for z in 'raw_effect own_mask reference_membership bootstrap_weights wE wG'.split()]
            x = x[None]
            k = 10
        if d4_table is not None and src == 'D4':
            f = np.load(d4_table)
            assert np.array_equal(f['query_ids'], d['rest_query_ids'])
            blocks = f['query_blocks']
            samples = np.random.default_rng(2026).choice(np.unique(blocks), size=(2000, 30))
            b = np.stack([(samples == i).sum(axis=1) for i in blocks], axis=1)
        q = x.shape[1]
        b = b / b.sum(1)[:, None]
        Y = y.reshape(2, q, -1)
        sh = (pm[:, :, :2] ** 2).sum(-1) / g / np.maximum(m, 1e-30)
        A = {}
        P = {}
        pis = {}
        for nm, ax in [('E', []), ('PC1', [0]), ('PC12', [0, 1]), ('PC345', [2, 3, 4]), ('G', list(range(5)))]:
            ac = m - bt * (pm[:, :, ax] ** 2).sum(-1) / g
            nc = nu - bt * (pv[:, :, ax] / 20 + lam[ax] / n).sum(-1) / g
            w = np.clip(1 - np.maximum(nc, 0) / np.maximum(ac, 1e-30), 0, 1)
            if nm in ['E', 'G']:
                np.testing.assert_allclose(w, (w0 if nm == 'E' else w5).reshape(w.shape), atol=1e-12, rtol=0)
            X = np.where(mask, -np.inf, x[:, None] * np.array([1.0, -1.0])[None, :, None, None] * w[:, None, None, :])
            p = top(X, k)
            pis[nm] = p
            A[nm] = (p * Y).sum(-1) / k
            P[nm] = (p * sh[:, None, None, :]).sum(-1) / k
        R = pd.DataFrame({a: z.mean((0, 1)) for a, z in A.items()})
        for j in ['PC1-E', 'PC12-E', 'PC345-E', 'G-E', 'G-PC12', 'G-PC345', 'PC12-PC345', 'PC12-PC1', 'G-PC12-PC345+E']:
            v = sum(((-1 if term.startswith('-') else 1) * R[term.strip('-')].values for term in j.replace('-', '+-').split('+'))) * 100
            results[src, j] = (v.mean(), b @ v)
        dpi = pis['G'] - pis['E']
        dv = (dpi * Y).sum(-1) / k * 100
        pur = -(dpi * sh[:, None, None, :]).sum(-1) / k * 100
        for nj, nk in [('PC345', 'E'), ('G', 'PC12'), ('PC12', 'E'), ('G', 'E')]:
            gap = pis[nj] - pis[nk]
            up = np.maximum(gap, 0)
            dn = np.maximum(-gap, 0)
            responses.append([src, nj + '-' + nk, 100 * np.mean((gap * sh[:, None, None, :]).sum(-1) / k), up.sum() / np.prod(gap.shape[:-1]), 100 * (up * Y).sum() / up.sum(), 100 * (dn * Y).sum() / dn.sum()])
        for rep in range(len(dv)):
            for di in range(2):
                for qi in range(q):
                    doses.append([src, rep, di, qi, dv[rep, di, qi], pur[rep, di, qi], P['E'][rep, di, qi] * 100])
        print(src, 'pooled and query-mean rho (approx.)', round(float(spearmanr(pur.flatten(), dv.flatten()).statistic), 2), round(float(spearmanr(pur.mean((0, 1)), dv.mean((0, 1))).statistic), 2))
        if src == 'D4':
            # Average precision on its native scale before ranking. Changes contain many ties.
            increments = pd.DataFrame(dict(query=np.tile(np.arange(q),2*len(dv)),
                gain=dv.ravel()/100,projected_fraction_change=pur.ravel()/100))
            query = increments.groupby('query').mean()
            vals = [spearmanr(x.gain,x.projected_fraction_change).statistic for x in (increments,query)]
            pd.DataFrame({'unit':['list','query'],'N':[len(increments),len(query)],
                'spearman_rho':vals}).to_csv(out/'baseline_association.csv',index=False)
        dm = P['E'] * 100
        tr = np.quantile(dm, [1 / 3, 2 / 3])
        grp = np.digitize(dm, tr)
        print(src, 'tertiles', np.array([dv[grp == i].mean() for i in range(3)]))
        hi = grp == 2
        lo = grp == 0

        def tmean(mask):
            return b @ (mask * dv).sum((0, 1)) / (b @ mask.sum((0, 1)))
        results[src, 'tertile_H-L'] = (dv[hi].mean() - dv[lo].mean(), tmean(hi) - tmean(lo))
        for nm, mk in [('H', hi), ('L', lo)]:
            results[src, 'tertile_' + nm] = (dv[mk].mean(), tmean(mk))
    for src, j in list(results):
        if src == 'D1':
            results['ExtMean', j] = [np.mean([results[d, j][ii] for d in ['D1', 'D2', 'D3']], axis=0) for ii in range(2)]
    values = []
    for (src, j), (p, bs) in results.items():
        lo, hi = np.percentile(bs, [2.5, 97.5])
        values.append([src, j, p, lo, hi])
    pd.DataFrame(responses, columns=['src', 'contrast', 'change_PC12_share_pp', 'turnover', 'precision_entrants_pct', 'precision_displaced_pct']).to_csv(out / 'seat_turnover.csv', index=False)
    pd.DataFrame(values, columns=['source', 'contrast', 'delta_pp', 'lo', 'hi']).to_csv(out / ('contrasts_main_bootstrap.csv' if d4_table is not None else 'contrasts.csv'), index=False)
    pd.DataFrame(doses, columns=['source', 'rep', 'dir', 'query', 'delta_pp', 'purge_pp', 'e_pct']).to_csv(out / 'doses.csv', index=False)
