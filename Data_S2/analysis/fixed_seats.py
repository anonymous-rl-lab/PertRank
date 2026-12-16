"""Post hoc decomposition on two pre-existing fixed gene panels. No refitting."""
from pathlib import Path
import json, sys, os
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
import scipy

base=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base.parent/'scientific/full/PertRank_Fixed_Target_20261211'
out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else base
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root/'engine'))
import fixed_target_engine as e

K=25
B=30
B1=10
sources=['RPE1','K562_essential','Jurkat','HepG2']
panels=[('P1','caches','baseline_confirmation',32),('P2','validation_caches','new_target_validation/original',64)]
rows=[]
validation=[]
for pid,cache,run,n_reps in panels:
  for ds in sources:
    loc=root/run/(ds+'__genes__b30')
    c=root/cache/ds
    panel=e.online_from_npz(c/'genes_online.npz','genes')
    panel.validate(K)
    ref=e.reference_from_npz(c/'genes_reference.npz')
    assert panel.candidate_ids==ref.candidate_ids and panel.query_ids==ref.query_ids
    ref_pi=e.bidirectional_memberships(ref.readouts,K,panel.eligibility)
    n,pool,q=panel.readouts.shape
    assert q==50
    total_s2=n*(B-B1)
    active=max(int(round(.40*n)),K+5)
    b2_ref=min(int(round(total_s2/active)),pool-B1)
    calibrations=json.loads((loc/'calibration.json').read_text())
    assert len(calibrations)==n_reps
    archived=pd.read_csv(loc/'results.csv').set_index(['repeat','method'])
    for cal in calibrations:
        rep=cal['repeat']
        rng=np.random.default_rng(cal['seed'])
        perms=np.asarray([rng.permutation(pool) for _ in range(n)])
        assert e.array_hash(perms)==cal['sample_hash'] and e.array_hash(perms[:,:B1])==cal['pilot_hash']
        pilot=e.stats_from_subsets(panel,[p[:B1] for p in perms])
        alloc={}; pi={}; scores={}; p25={}
        for a,beta in [('Eucl',0.),('Geom',cal['beta'])]:
            weight=e.compute_pertrank_weights(pilot,panel,beta)
            u=e.compute_boundary_acquisition(pilot,weight,panel,b2_ref,K,.5)
            add=e.balanced_active_allocation(u,total_s2,active,pool-B1,panel.candidate_ids)
            alloc[a]=add
            st=e.stats_from_subsets(panel,[perms[j,:B1+int(x)] for j,x in enumerate(add)])
            assert int(st.counts.sum())==n*B
            for s,b in [('Eucl',0.),('Geom',cal['beta'])]:
                tag=a[0]+s[0]
                rec=archived.loc[(rep,'BA_'+a+'A_'+s+'S')]
                y=st.readout_mean*e.compute_pertrank_weights(st,panel,b)[:,None]
                assert e.array_hash(add)==rec.allocation_hash and rec.sample_hash==cal['sample_hash']
                assert e.array_hash(y)==rec.prediction_hash,(ds,pid,rep,tag)
                members=e.bidirectional_memberships(y,K,panel.eligibility)
                pi[tag]=members; scores[tag]=y; p25[tag]=float(rec.p_at_25)
                replay=np.mean(np.sum(members*ref_pi,axis=2)/K)
                assert abs(replay-p25[tag])<1e-12
                validation.append((pid,ds,rep,tag,replay-p25[tag]))
        ag,ae=alloc['Geom'],alloc['Eucl']
        groups={'more':ag>ae,'less':ag<ae,'same':ag==ae,
            'more_new':(ag>ae)&(ae==0),'more_extra':(ag>ae)&(ae>0),
            'less_lost':(ag<ae)&(ag==0),'less_extra':(ag<ae)&(ag>0),
            'same_added':(ag==ae)&(ag>0),'same_pilot':(ag==ae)&(ag==0),
            'all':np.ones(n,bool)}
        for test,base_tag in [('GE','EE'),('GG','EG')]:
            eq=groups['same']
            assert np.array_equal(scores[test][eq],scores[base_tag][eq])
            diff=pi[test]-pi[base_tag]
            incoming=np.maximum(diff,0); outgoing=np.maximum(-diff,0)
            assert np.max(np.abs(diff.sum(axis=2)))<1e-10
            # Average first over all 50 genes x two tails, keeping candidate index.
            X=np.stack([v.mean(axis=(0,1)) for v in (incoming,outgoing,incoming*ref_pi,outgoing*ref_pi,pi[test]*ref_pi,pi[base_tag]*ref_pi)])
            entries={}
            for name,mask in groups.items():
                swap_in,swap_out,ref_in,ref_out,test_hits,base_hits=X[:,mask].sum(axis=1)
                net=ref_in-ref_out
                assert abs(net-(test_hits-base_hits))<1e-10
                entries[name]=net
                rows.append(dict(panel=pid,source=ds,repeat=rep,contrast=test+'-'+base_tag,group=name,
                    n_targets=int(mask.sum()),n_target_total=n,delta_cells=int((ag-ae)[mask].sum()),
                    seats_in=swap_in,seats_out=swap_out,ref_in=ref_in,ref_out=ref_out,net_ref=net,
                    delta_pp=100*net/K,test_p25_part=test_hits/K,base_p25_part=base_hits/K))
            assert abs(sum(entries[k] for k in ('more','less','same'))-entries['all'])<1e-10
            for key,sub in [('more',['more_new','more_extra']),('less',['less_lost','less_extra']),('same',['same_added','same_pilot'])]:
                assert abs(entries[key]-sum(entries[k] for k in sub))<1e-10
            assert abs(entries['all']/K-p25[test]+p25[base_tag])<1e-12
    print(pid,ds,'verified',n_reps,'repeats',flush=True)
data=pd.DataFrame(rows)
data.to_csv(out/'fixed_seats_repeats.csv',index=False)
metrics=data.columns[5:].tolist()
source=data.groupby(['panel','source','contrast','group'],sort=False)[metrics].mean().reset_index()
overall=source.groupby(['panel','contrast','group'],sort=False)[metrics].mean().reset_index()
overall.insert(1,'source','ALL')
all_means=pd.concat([source,overall],ignore_index=True)
all_means.to_csv(out/'fixed_seats_means.csv',index=False,float_format='%.12g')
overview=overall[overall.group.isin(['more','less','same','all'])]
overview.to_csv(out/'fixed_seats_overview.csv',index=False,float_format='%.12g')
print(overview.round(7).to_string(index=False))
checks=overall[overall.group=='all'].delta_pp.to_numpy()
assert np.max(np.abs(checks-np.array([-.0471,.0803,.0528,.1856])))<.00005
print('Validated',len(validation),'record hashes and precision scores. Maximum score deviation:',max(abs(v[-1]) for v in validation))
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__,'pandas',pd.__version__)
