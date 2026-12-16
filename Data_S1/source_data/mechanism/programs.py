"""Six fixed programs. Recompute selection, directed utility, replacements and exploratory gates."""
import itertools
import json
import numpy as np
import pandas as pd


def top(score, keep):
    cut = np.partition(score[keep], -10)[-10]
    hi = keep & (score > cut)
    tie = keep & (score == cut)
    return hi + tie * ((10-hi.sum()) / tie.sum())


def tasks(src):
    sc = np.load(src/'module3_sciplex_frozen_tasks.npz')
    for name in [k.split('__candidate_ids')[0] for k in sc.files if k.endswith('__candidate_ids')]:
        g = lambda key: sc[name+'__'+key]
        names = g('program_names')
        yield ('sci-Plex3',name,names,g('program_control_sd'),g('candidate_ids'),
               np.ones((6,len(g('candidate_ids'))),bool),g('raw_effects'),g('ash_effects'),
               g('w0'),g('wM'),g('ref_effects'))
    d = np.load(src/'module3_d3_frozen_subspace.npz')
    for i,name in enumerate(('B3_original20','R20_rep0','R20_rep1')):
        yield ('D3',name,d['program_names'],d['control_scale'],d['target_names'],
               d['eligible_mask'],d['raw_effects'][i],d['ash_effects'][i],d['weights0'][i],
               d['weightsM'][i],d['ref_effects'])


def main(src, out, data):
    annotations = pd.read_csv(src/'gsm4150378_compound_moa_annotations.csv').set_index('catalog_number')
    mapping = json.loads((src/'class_mapping.json').read_text())
    rows,check,changes,labels,probes = [],[],[],[],[]
    for bench,task,names,sd,ids,mask,raw,ash,w0,wg,ref in tasks(src):
        line,fold = task.split('__') if bench=='sci-Plex3' else ('D3',task)
        if bench=='sci-Plex3':
            pathway = annotations.loc[ids,'pathway_level_1']
            on = np.array([pathway.isin(mapping[p]).values for p in names],int)
            epi = (pathway=='Epigenetic regulation').to_numpy()
        scaled = sd * np.where(names=='HALLMARK_INTERFERON_GAMMA_RESPONSE',4.,1.)
        assert set(names[sd>sd.mean()]) == {'HALLMARK_E2F_TARGETS','HALLMARK_G2M_CHECKPOINT'}
        for pi,program in enumerate(names):
            for readout,base in [('raw',raw),('ASH',ash)]:
                for direction,sign in [('up',1),('down',-1)]:
                    x = sign * base[:,pi]
                    y = sign * ref[:,pi]
                    def select(vec): return top(vec, mask[pi])
                    e,g = select(w0*x),select(wg*x)
                    u,v = e@y/10, g@y/10
                    raw_u = select(x)@y/10
                    native = select(sign*ash[:,pi])@y/10
                    gate = v if sd[pi]<=sd.mean() else u
                    rows.append([bench,line,task,fold,program,readout,direction,u,v,gate,raw_u,native,
                                 v-u,gate-u,gate-v,v-native,u-native,gate-native])
                    # Positive rescaling leaves already-standardized scores and held-out values fixed.
                    for variant,use in [('original_six',sd[pi]<=sd.mean()),
                                        ('IFNG_unit_x4',scaled[pi]<=scaled.mean()),('each_program_alone',True)]:
                        probes.append([bench,readout,variant,(v-u) if use else 0.0])
                    gain,loss = np.maximum(g-e,0),np.maximum(e-g,0)
                    assert abs(gain.sum()-loss.sum()) < 1e-10
                    changes.append([bench,task,program,readout,direction,gain.sum(),gain@y,loss@y,v-u])
                    if bench=='sci-Plex3':
                        for suffix,score in [('one',raw_u),('w0',u),('wM',v)]:
                            check.append([line,fold,program,sign,readout.lower()+'_'+suffix,score])
                        labels.append([task,direction,program,readout,*list(on@(g-e)),(g-e)@epi,
                                       gain@on[pi],loss@on[pi]])
    keys = ['cell_line','culture_fold','program','query_direction','arm']
    v = pd.DataFrame(check,columns=keys+['calc']).merge(
        pd.read_csv(data/'method_list_scores.csv'),on=keys,validate='one_to_one')
    assert len(v)==432
    np.testing.assert_allclose(v.calc,v.utility,rtol=0,atol=1e-12)
    fields = ('benchmark source input fold program readout direction U_E U_G U_gate U_unweighted '
              'U_nativeASH G_minus_E gate_minus_E gate_minus_G G_minus_nativeASH E_minus_nativeASH gate_minus_nativeASH').split()
    t = pd.DataFrame(rows,columns=fields)
    t.to_csv(out/'all_lists.csv',index=False)
    cols=['benchmark','readout']
    for name,group in [('overall',[]),('direction',['direction']),('source',['source']),('input',['input']),
                       ('program',['program']),('program_direction',['program','direction'])]:
        t.groupby(cols+group)[fields[7:]].mean().to_csv(out/(name+'.csv'))
    drop = pd.concat([t[t.program!=p].assign(omitted=p) for p in names])
    drop.groupby(cols+['omitted'])[fields[7:]].mean().to_csv(out/'leave_program_out_frozen_gate.csv')
    pd.DataFrame(probes,columns=cols+['variant','gate_minus_E']).groupby(
        cols+['variant']).mean().to_csv(out/'unit_panel_probe_summary.csv')
    changes = pd.DataFrame(changes,columns=['benchmark','input','program','readout','direction','mass',
                                              'entry_sum','exit_sum','G_minus_E'])
    np.testing.assert_allclose(changes.G_minus_E,(changes.entry_sum-changes.exit_sum)/10,atol=1e-12)
    changes.to_csv(out/'swaps_by_list.csv',index=False)
    summary = []
    for dr,g in [('pooled',changes),*list(changes.groupby('direction'))]:
        for (b,r,p),h in g.groupby(cols+['program']):
            w=h.mass.sum()
            entry,exit_ = (h.entry_sum.sum()/w,h.exit_sum.sum()/w) if w else (np.nan,np.nan)
            summary.append([b,r,p,dr,len(h),w,w/len(h),entry,exit_,h.G_minus_E.mean()])
    pd.DataFrame(summary,columns=cols+['program','direction','lists','mass','per_list','in_mean',
                                       'out_mean','G_minus_E']).to_csv(out/'swaps_by_program.csv',index=False)
    # Auxiliary category endpoint. Reassign labels across six programs, holding lists fixed.
    category = pd.DataFrame(labels,columns=['task','direction','program','readout',*names,'epi','in','out'])
    perm = np.array(list(itertools.permutations(range(6))))
    results = []
    for r,h in category.groupby('readout'):
        mat = h.groupby('program')[list(names)].sum().loc[names].to_numpy()
        values = mat[np.arange(6),perm].sum(1)
        np.testing.assert_allclose(values[0],h['in'].sum()-h['out'].sum(),atol=1e-10)
        results.append([r,len(h),h['in'].sum(),h['out'].sum(),values[0],h.epi.sum(),
                        values[0]*100/(10*len(h)),len(values),int((values>=values[0]).sum())])
    pd.DataFrame(results,columns=['readout','lists','in','out','net','epigenetic_net','pp',
                                  'permutations','at_or_above']).to_csv(out/'category_matching.csv',index=False)

