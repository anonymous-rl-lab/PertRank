"""Matched axis contrasts, candidate ranks and annotation/reference intersections."""
import numpy as np
import pandas as pd

def main(src, out, d4, extdata, tf, chip):
    s = np.load(src / 'module1_surgical_axis_moments.npz')

    def wpart(d, idx, t):
        if d == 'rest':
            en = s['D4_aE'].T
            nu = s['D4_nuE'].T
            pe = s['D4_pe'].transpose(1, 0, 2)
            pv = s['D4_pv'].transpose(1, 0, 2)
            key = 'D4_'
            g = s[key + 'g']
        else:
            key = 'Ext_' + d + '_'
            g = s[key + 'G']
            tl = list(s[key + 'target_symbols'])
            ix = [tl.index(x) for x in t]
            en, nu, pe, pv = [s[key + j][ix][None] for j in ['m2', 'nu0', 'pm', 'pv']]
        b = s[key + 'beta']
        lam = s[key + 'lam']
        nc = s[key + 'nc']
        ea = (pe[..., idx] ** 2).sum(-1) / g
        nv = (pv[..., idx] / 20 + lam[idx] / nc).sum(-1) / g
        return (np.clip(1 - (nu - b * nv) / np.maximum(en - b * ea, 1e-30), 0, 1), ea / en, nv / nu)
    rows = []
    case = []
    for d in ['rest', 'stim', 'D1', 'D2', 'D3']:
        ext = d.startswith('D')
        nn = extdata if ext else d4
        f = lambda k: nn[d + '_' + k]
        k = 10 if ext else 25
        t = f('target_symbols').astype(str)
        q = f('query_symbols').astype(str)
        m = f('own_mask')
        y = f('raw_effect')[None] if ext else f('effect')
        refs = f('reference_membership').reshape(1, 2, len(q), len(t))
        assert np.allclose(refs.sum(-1), k)
        priors = {'TF': tf} if d == 'rest' else {'TF': tf, 'TF_chip': tf | chip}
        ann = {lab: np.array([[(a, z) in priors[lab] for a in t] for z in q])[None, None] for lab in priors}
        B = f('bootstrap_weights').astype(float)
        B /= B.sum(1, keepdims=True)
        arms = {'E': [], 'A': [0, 1], 'B': [2, 3, 4], 'AB': list(range(5))} if d != 'stim' else {'E': [], 'AB': list(range(5))}
        for name, idx in arms.items():
            if d != 'stim':
                w, ea, nv = wpart(d, idx, t)
                if name in ['E', 'AB']:
                    np.testing.assert_allclose(w, f('wE' if name == 'E' else 'wG').reshape(w.shape), rtol=0, atol=2e-12)
            else:
                w = f('wE' if name == 'E' else 'wG')
            sc = np.where(m[None, None], -np.inf, np.array([1, -1])[None, :, None, None] * y[:, None] * w[:, None, None, :])
            cut = np.partition(sc, -k, axis=-1)[..., -k, None]
            h = sc > cut
            b = sc == cut
            pg = h + b * ((k - h.sum(-1, keepdims=True)) / b.sum(-1, keepdims=True))
            assert np.allclose(pg.sum(-1), k)
            if d == 'D1':
                qi = list(q).index('GBP1')
                sg = sc[0, 1, qi]
                for target in ['STAT1', 'IRF9', 'EGR3', 'ZNF217']:
                    ti = list(t).index(target)
                    case.append(dict(target=target, arm=name, rank=1 + np.sum(sg > sg[ti]), weight=w[0, ti], energy_share=ea[0, ti], noise_share=nv[0, ti], rank_score=sg[ti], ref=refs[0, 1, qi, ti], tf=ann['TF'][0, 0, qi, ti], chip_plus=ann['TF_chip'][0, 0, qi, ti], list_hits=(pg * refs)[0, 1, qi].sum()))
            if name == 'E':
                pe = pg
                continue
            dif = pg - pe
            for lab, flag in ann.items():
                row = dict(cohort=d, arm=name, prior=lab, n_lists=int(np.prod(dif.shape[:-1])), K=k)
                for l, v in [('anno', flag), ('hit', refs), ('both', flag * refs), ('other_hit', ~flag * refs)]:
                    score = (dif * v).sum(-1).mean((0, 1)) * 100 / k
                    row[l + '_in'] = np.maximum(dif * v, 0).sum()
                    row[l + '_out'] = np.maximum(-dif * v, 0).sum()
                    row[l + '_pp'] = score.mean()
                    row[l + '_boot'] = B @ score
                assert abs(row['both_pp'] + row['other_hit_pp'] - row['hit_pp']) < 1e-10
                rows.append(row)
    df = pd.DataFrame(rows)
    new = []
    for (arm, prior), g in df[df.cohort.str.startswith('D')].groupby(['arm', 'prior']):
        row = dict(cohort='External', arm=arm, prior=prior, K=10)
        for c in df.columns[3:]:
            if c == 'K':
                continue
            row[c] = sum(g[c]) / (3 if c.endswith(('_pp', '_boot')) else 1)
        new.append(row)
    df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
    for c in list(df):
        if c.endswith('_boot'):
            df[c[:-4] + 'lo'], df[c[:-4] + 'hi'] = np.quantile(np.stack(df.pop(c)), [0.025, 0.975], axis=1)
    df.to_csv(out / 'support.csv', index=False)
    pd.DataFrame(case).to_csv(out / 'gbp1.csv', index=False)
    overlap = []
    individual = []
    for d in ['rest', 'D1', 'D2', 'D3']:
        ext = d != 'rest'
        nn = extdata if ext else d4
        f = lambda k: nn[d + '_' + k]
        k = 10 if ext else 25
        t = f('target_symbols').astype(str)
        q = f('query_symbols').astype(str)
        m = f('own_mask')
        y = f('raw_effect')[None] if ext else f('effect')
        refs = f('reference_membership').reshape(1, 2, len(q), len(t))
        W = {}
        P = {}
        for name, idx in [('E', []), ('A', [0, 1]), ('B', [2, 3, 4]), ('AB', list(range(5)))]:
            w, ea, nv = wpart(d, idx, t)
            W[name] = w
            sc = np.where(m[None, None], -np.inf, np.array([1, -1])[None, :, None, None] * y[:, None] * w[:, None, None, :])
            cut = np.partition(sc, -k, axis=-1)[..., -k, None]
            h = sc > cut
            b = sc == cut
            P[name] = h + b * ((k - h.sum(-1, keepdims=True)) / b.sum(-1, keepdims=True))
        dp = P['B'] - P['E']
        dq = P['AB'] - P['A']
        same = np.where(dp * dq > 0, np.sign(dp) * np.minimum(np.abs(dp), np.abs(dq)), 0)
        db = W['B'] - W['E']
        db2 = W['AB'] - W['A']
        same_w = db * db2 > 0
        opp_w = db * db2 < 0
        individual.append([d, db.size, same_w.sum(), opp_w.sum(), np.sum((db == 0) & (db2 == 0)), np.sum((db == 0) ^ (db2 == 0))])
        for arm, r in [('B-E', dp), ('AB-A', dq)]:
            for group, dd in [('common', same), ('different', r - same), ('all', r), ('shift_same_sign', r * same_w[:, None, None, :]), ('shift_opposite_sign', r * opp_w[:, None, None, :])]:
                a = np.maximum(0, dd)
                o = np.maximum(0, -dd)
                overlap.append([d, arm, group, a.sum(), o.sum(), (a * refs).sum(), (o * refs).sum(), (dd * refs).sum(-1).mean() * 100 / k])
    aa = pd.DataFrame(overlap, columns=['cohort', 'change', 'component', 'in', 'out', 'hit_in', 'hit_out', 'dp_pp'])
    aa.to_csv(out / 'same_axis.csv', index=False)
    bb = pd.DataFrame(individual, columns=['cohort', 'n', 'same', 'opp', 'both_zero', 'one_zero'])
    bb.to_csv(out / 'weight_signs.csv', index=False)
