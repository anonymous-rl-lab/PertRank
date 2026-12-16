#!/usr/bin/env python3
"""Reproduce all fixed-source/query contrasts and the post hoc GBP1 example.

This script evaluates already fitted weights. It contains no tuning, fitting,
candidate filtering, or automatic favorable-case selection.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
K = 10
CASE_ID = 'ENSG00000117228'  # GBP1, chosen post hoc and held fixed here.
CASE_TARGETS = ['STAT1','IRF9','EGR3','ZNF217']

def load_npz(path):
    with np.load(path,allow_pickle=True) as f:
        return {k:f[k] for k in f.files}

def memberships(values, excluded):
    scores = np.concatenate([values,-values],axis=0).copy()
    mask = np.concatenate([excluded,excluded])
    scores[mask] = -np.inf
    cutoff = np.partition(scores,scores.shape[1]-K,axis=1)[:,-K,None]
    above, tied = scores>cutoff, scores==cutoff
    p = above.astype(float)+tied*((K-above.sum(1))/tied.sum(1))[:,None]
    assert np.allclose(p.sum(1),K,rtol=0,atol=1e-12)
    assert not p[mask].any()
    return p

def safe_mean(x):
    return float(np.mean(x))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    ap.add_argument('--out',type=Path,default=ROOT)
    args=ap.parse_args(); inp=args.inputs.resolve(); out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((inp/'manifest.json').read_text())
    for f in manifest['inputs']:
        assert hashlib.sha256((inp/f['file']).read_bytes()).hexdigest()==f['sha256'],f['file']
    symbols=json.loads((inp/'tcell_gene_symbols.json').read_text())['symbols']
    ref=load_npz(inp/'query_reference.npz')
    rq={x:i for i,x in enumerate(ref['query_ids'])};rt={x:i for i,x in enumerate(ref['target_symbols'])}
    archived_scores=pd.read_csv(inp/'original_SN20_RNA_scores.csv')
    archived_accounting=pd.read_csv(inp/'original_SN20_archived_nomination_accounting.csv')
    allqueries=[];changed=[];case_candidates=[];source_rows=[];sames=[];valid=[];own=[]
    data={}
    for s in ['D1','D2','D3']:
        z=load_npz(inp/f'{s}_predictions_locked.npz');q=z['query_ids'];ts=z['target_symbols'];y=z['raw_effect']
        assert np.isfinite(y).all()
        truth=ref['mean_effect'][np.ix_([rq[x] for x in q],[rt[x] for x in ts])]
        weights=[z['w0y'],z['W1']]
        pred=[memberships(y*w[None,:],z['own_mask']) for w in weights]
        for i,p in enumerate(pred):
            assert np.array_equal(p,z['top10_probability'][i+1]),(s,i,'membership mismatch')
        pref=memberships(truth,z['own_mask']);pE,pG=pred;diff=pG-pE
        effect=np.concatenate([truth,-truth],axis=0)
        precision=[(p*pref).sum(1)/K for p in pred]
        utility=[(p*effect).sum(1)/K for p in pred]
        moved=np.maximum(diff,0).sum(1)
        added=(np.maximum(diff,0)*pref).sum(1);removed=(np.maximum(-diff,0)*pref).sum(1)
        vals={'source':s,'n_queries':len(q),'n_candidates':len(ts),'n_query_directions':2*len(q),
              'P10_E':safe_mean(precision[0]),'P10_G':safe_mean(precision[1]),
              'delta_P10':safe_mean(precision[1]-precision[0]),'mean_slots_moved':safe_mean(moved),
              'mean_reference_members_added':safe_mean(added),'mean_reference_members_removed':safe_mean(removed),
              'positive_query_directions':int(np.sum(precision[1]-precision[0]>1e-12)),
              'negative_query_directions':int(np.sum(precision[1]-precision[0]<-1e-12)),
              'unchanged_query_directions':int(np.sum(abs(precision[1]-precision[0])<=1e-12))}
        errors=[]
        for j,m in enumerate(['Euclidean','PertRank']):
            a=archived_scores[(archived_scores.source==s+'_Rest')&(archived_scores.method==m)]
            errors.append(abs(precision[j].mean()-a.iloc[0].P10))
        a=archived_accounting[(archived_accounting.source==s+'_Rest')&(archived_accounting.contrast=='PertRank_minus_Euclidean')].iloc[0]
        for k in ['mean_slots_moved','mean_reference_members_added','mean_reference_members_removed']:
            errors.append(abs(vals[k]-a[k]))
        assert max(errors)<1e-12,(s,errors)
        valid.append({'source':s,'membership_exactly_matches_archive':True,'maximum_summary_reproduction_error':max(errors)})
        source_rows.append(vals)
        for direction,d,offset in [('increase',1,0),('decrease',-1,len(q))]:
            ranks=[rankdata(np.where(z['own_mask'],np.inf,-d*y*w[None,:]),axis=1,method='average') for w in weights]
            ranks_ref=rankdata(np.where(z['own_mask'],np.inf,-d*truth),axis=1,method='average')
            for qi,query in enumerate(q):
                li=qi+offset
                qr={'source':s,'query_id':query,'query_symbol':symbols.get(query,query),'direction':direction,
                    'P10_E':precision[0][li],'P10_G':precision[1][li],'delta_P10':precision[1][li]-precision[0][li],
                    'moved':moved[li],'reference_added':added[li],'reference_removed':removed[li],
                    'response_U_E':utility[0][li],'response_U_G':utility[1][li]}
                allqueries.append(qr)
                for j,t in enumerate(ts):
                    if diff[li,j]==0 and query!=CASE_ID:continue
                    r={'source':s,'query_id':query,'query_symbol':symbols.get(query,query),'direction':direction,
                       'target_id':z['target_ids'][j],'target_symbol':t,'raw_effect':y[qi,j],
                       'weight_E':weights[0][j],'weight_G':weights[1][j],
                       'score_E':d*y[qi,j]*weights[0][j],'score_G':d*y[qi,j]*weights[1][j],
                       'rank_E':ranks[0][qi,j],'rank_G':ranks[1][qi,j],
                       'reference_effect':truth[qi,j],'reference_directed_effect':d*truth[qi,j],
                       'reference_rank':ranks_ref[qi,j],'membership_E':pE[li,j],'membership_G':pG[li,j],
                       'membership_reference':pref[li,j],'membership_delta':diff[li,j],
                       'P10_contribution':diff[li,j]*pref[li,j]/K,
                       'response_contribution':diff[li,j]*d*truth[qi,j]/K}
                    if diff[li,j]!=0: changed.append(r)
                    if query==CASE_ID:case_candidates.append(r)
                if query==CASE_ID and direction=='decrease':
                    sames.append({**qr,'status':'original_query_retained'})
        if CASE_ID not in q:sames.append({'source':s,'query_id':CASE_ID,'query_symbol':'GBP1','direction':'decrease','status':'absent_from_frozen_query_panel'})
        if s=='D1':
            for t in CASE_TARGETS:
                j=list(ts).index(t);tid=z['target_ids'][j]
                own.append({'source':s,'target':t,'target_id':tid,
                    'shallow_own_effect':float(y[list(q).index(tid),j]) if tid in q else None,
                    'shallow_own_status':'available_on_frozen_query_axis' if tid in q else 'not_retained_on_query_axis',
                    'reference_own_effect':float(ref['mean_effect'][rq[tid],rt[t]]) if tid in rq else None,
                    'reference_own_status':'available_on_retained_reference_query_axis' if tid in rq else 'not_retained_on_reference_query_axis',
                    'guide_identity_status':'not_present_in_compact_inputs; not inferred',
                    'interpretation':'A negative own effect is observed suppression on its native expression scale, not a knockdown test or efficacy percentage.'})
        data[s]={'z':z,'pE':pE,'pG':pG,'pref':pref,'truth':truth}
    aq=pd.DataFrame(allqueries);ac=pd.DataFrame(changed);cc=pd.DataFrame(case_candidates)
    aq.to_csv(out/'all_query_direction_effects.csv',index=False)
    ac.to_csv(out/'all_changed_candidates.csv',index=False)
    pd.DataFrame(source_rows).to_csv(out/'all_source_summary.csv',index=False)
    cc.to_csv(out/'GBP1_all_candidates_both_sources_and_directions.csv',index=False)
    pd.DataFrame(sames).to_csv(out/'GBP1_same_query_across_sources.csv',index=False)
    pd.DataFrame(own).to_csv(out/'GBP1_changed_candidates_own_gene_evidence.csv',index=False)
    case=cc[(cc.source=='D1')&(cc.direction=='decrease')].copy()
    case.to_csv(out/'GBP1_D1_complete_candidate_ledger.csv',index=False)
    for arm in ['E','G','reference']:
        case[case['membership_'+arm]>0].sort_values('rank_'+arm if arm!='reference' else 'reference_rank').to_csv(out/f'GBP1_D1_top10_{arm}.csv',index=False)
    c=case[case.membership_delta!=0].copy().set_index('target_symbol').loc[CASE_TARGETS].reset_index()
    assert len(c)==4 and c.membership_delta.sum()==0 and set(c[c.membership_delta>0].target_symbol)=={'STAT1','IRF9'}
    case_summary=aq[(aq.source=='D1')&(aq.query_id==CASE_ID)&(aq.direction=='decrease')].iloc[0]
    assert abs(c.response_contribution.sum()-(case_summary.response_U_G-case_summary.response_U_E))<1e-14
    assert abs(c.P10_contribution.sum()-case_summary.delta_P10)<1e-14
    c.to_csv(out/'Figure_3_SourceData_changed_candidates.csv',index=False)
    pd.DataFrame([case_summary]).to_csv(out/'Figure_3_SourceData_complete_list.csv',index=False)

    # Independently reconstruct the metric-weight relation from retained per-cell moments.
    m=load_npz(inp/'D1_shallow_cells.npz');gram=m['gram'];n=gram.shape[1];projection=m['projected'];beta=float(m['beta'])
    energy_E=gram.sum((1,2))/n**2
    noise_E=(np.trace(gram,axis1=1,axis2=2)-gram.sum((1,2))/n)/(n-1)/n+float(m['trC'])/float(m['n_control'])
    pc_energy=(projection.mean(1)**2).sum(1)
    pc_noise=projection.var(1,ddof=1).sum(1)/n+m['lam'].sum()/float(m['n_control'])
    energy_G=energy_E-beta*pc_energy;noise_G=noise_E-beta*pc_noise
    wE=np.clip(1-noise_E/energy_E,0,1);wG=np.clip(1-noise_G/energy_G,0,1)
    weight_errors={'Euclidean':float(abs(wE-m['expected_w0']).max()),'geometry':float(abs(wG-m['expected_wM']).max())}
    assert max(weight_errors.values())<5e-13
    assert np.array_equal(m['target_symbols'],data['D1']['z']['target_symbols'])
    assert np.max(abs(wG-data['D1']['z']['W1']))<5e-13
    energy=pd.DataFrame({'target_symbol':m['target_symbols'],'energy_E':energy_E,'noise_E':noise_E,
            'energy_G':energy_G,'noise_G':noise_G,'control_PC_energy':pc_energy,'control_PC_noise':pc_noise,
            'weight_E_reconstructed':wE,'weight_G_reconstructed':wG,
            'beta':beta,'weight_gene_count':int(m['G']),'input_cell_count':n,'control_cell_count':int(m['n_control'])})
    energy.to_csv(out/'D1_weight_energy_accounting_all_targets.csv',index=False)
    energy[energy.target_symbol.isin(CASE_TARGETS)].to_csv(out/'GBP1_changed_candidates_weight_energy.csv',index=False)

    # Reuse the two original 500-draw reference-sensitivity schemes.
    sensitivities={}; drawrows=[]; memberrows=[]
    z=data['D1']['z'];li=list(z['query_ids']).index(CASE_ID)+len(z['query_ids']);diff=data['D1']['pG'][li]-data['D1']['pE'][li]
    for scheme in ['shared_labels','batch_separate']:
        dr=load_npz(inp/f'D1_draws_{scheme}.npz')
        assert np.array_equal(dr['query_ids'],z['query_ids']) and np.array_equal(dr['target_ids'],z['target_ids'])
        full=np.bitwise_xor.accumulate(dr['definite_xor'].T,axis=0)
        part=np.bitwise_xor.accumulate(dr['fractional_xor'].T,axis=0)
        powers=np.left_shift(np.uint64(1),np.arange(len(z['target_ids']),dtype=np.uint64))
        a=(full[:,li,None]&powers)!=0;b=(part[:,li,None]&powers)!=0
        f=np.divide(K-a.sum(1),b.sum(1),out=np.zeros(len(a)),where=b.sum(1)>0)
        p=a.astype(float)+b*f[:,None];assert np.allclose(p.sum(1),K,rtol=0,atol=1e-12)
        pE=p@data['D1']['pE'][li]/K;pG=p@data['D1']['pG'][li]/K;delta=pG-pE
        sensitivities[scheme]={'n_existing_reference_draws':len(delta),'mean_delta_P10':float(delta.mean()),
            'median_delta_P10':float(np.median(delta)),'empirical_2p5_97p5_range':np.quantile(delta,[.025,.975]).tolist(),
            'min_delta_P10':float(delta.min()),'max_delta_P10':float(delta.max()),'fraction_positive':float(np.mean(delta>1e-12))}
        for i in range(len(p)):drawrows.append({'scheme':scheme,'draw':i,'P10_E':pE[i],'P10_G':pG[i],'delta_P10':delta[i]})
        for t in CASE_TARGETS:
            j=list(z['target_symbols']).index(t);memberrows.append({'scheme':scheme,'candidate':t,'reference_membership_frequency':float(p[:,j].mean())})
    pd.DataFrame(drawrows).to_csv(out/'GBP1_existing_reference_draws.csv',index=False)
    pd.DataFrame(memberrows).to_csv(out/'GBP1_existing_reference_membership_frequencies.csv',index=False)
    (out/'GBP1_reference_sensitivity.json').write_text(json.dumps({'interpretation':'Existing reference-side sensitivity conditional on fixed predictions. Not new biological replicates, a population confidence interval, or confirmatory case testing.','schemes':sensitivities},indent=2)+'\n')
    valid_report={'status':'PASS','analysis_identity':'POST_HOC_EXPLANATION_OF_EXISTING_EVALUATION',
        'input_hashes_checked':len(manifest['inputs']),'sources':valid,'weight_reconstruction_max_absolute_error':weight_errors,
        'all_query_direction_count':len(aq),'all_changed_candidate_rows':len(ac),
        'case_membership_contributions_reproduce_complete_list':True,
        'same_external_reference_shared_across_sources':True,
        'case_delta_P10':float(case_summary.delta_P10),'case_delta_response':float(c.response_contribution.sum()),
        'reference_response_unit':'donor-averaged knockout-minus-matched-control difference in log2(CPM + 1)',
        'selection_disclosure':'GBP1 was selected after inspecting fixed-query candidate changes, including other immune-related and responsive queries. It is not a new validation dataset or a prospective endpoint.',
        'no_method_parameter_or_pool_changed':True}
    (out/'VALIDATION.json').write_text(json.dumps(valid_report,indent=2)+'\n')
    print(json.dumps(valid_report,indent=2))

if __name__=='__main__': main()
