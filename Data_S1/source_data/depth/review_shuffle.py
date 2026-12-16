"""Post hoc: shuffle extra depths ONLY among CF's selected recipients, fixed depth histogram."""
import sys,os,tempfile,json,runpy
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import pandas as pd
import numpy as np
from pertrank_decisions.engine import fixed_target_engine as e
D=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
assert __debug__ and not out.exists()

sys.path.insert(0,str(D/'analysis'))
from assignment import PANELS, SOURCES, fixed_scores, fast_p25
from concurrent.futures import ProcessPoolExecutor

def process(args):
    root,pi,si=args
    src=SOURCES[si]
    pid,cache,loc,num=PANELS[pi]
    p=e.online_from_npz(root/cache/src/'genes_online.npz')
    p.validate(25)
    n,B,size=p.readouts.shape
    folder=root/loc/(src+'__genes__b30')
    stored=pd.read_csv(folder/'results.csv').set_index(['repeat','method'])
    cals=json.loads((folder/'calibration.json').read_text())
    rows=[];ref=None
    for cal in cals:
        rep,b=cal['repeat'],cal['beta']
        rng=np.random.default_rng(cal['seed'])
        order=np.array([rng.permutation(B) for j in range(n)])
        assert e.array_hash(order)==cal['sample_hash']
        pilot=e.stats_from_subsets(p,order[:,:10])
        w=e.compute_pertrank_weights(pilot,p,b)
        u=e.compute_boundary_acquisition(pilot,w,p,min(round(20*n/round(.4*n)),B-10),25,.5)
        add=e.capped_fractional_allocation(u,20*n,B-10,p.candidate_ids,.45,8)
        z=stored.loc[(rep,'CF_GeomA_GeomS')]
        assert e.array_hash(add)==z.allocation_hash
        chosen=np.nonzero(add>0)[0]
        rng=np.random.default_rng(np.random.SeedSequence([390215,pi,si,rep]))
        A=np.tile(add,(33,1))
        for j in range(1,33):A[j,chosen]=rng.permutation(add[chosen])
        assert np.all(np.sort(A,axis=1)==np.sort(add)) and np.all((A>0)==(add>0))
        # Cumulative sufficient statistics of each candidate's own permutation.
        ids=np.arange(n)[:,None]
        y=p.readouts[ids,order].astype(float)
        P=p.projections[ids,order].astype(float)
        G=p.gram[ids[:,:,None], order[:,:,None],order[:,None,:]].astype(float)
        cnt=np.arange(1,B+1)[None,:]
        sums=G.cumsum(1).cumsum(2).diagonal(axis1=1,axis2=2)
        t=G.diagonal(axis1=1,axis2=2).cumsum(1)
        a=sums/(cnt**2*p.G)
        v=(t-sums/cnt)/(np.maximum(cnt-1,1)*p.G)
        pm=P.cumsum(1)/cnt[:,:,None]
        pv=((P**2).cumsum(1)-cnt[:,:,None]*pm**2)/np.maximum(cnt-1,1)[:,:,None]
        eng=a-b*(pm**2).sum(2)/p.G
        noise=(v-b*pv.sum(2)/p.G)/cnt+(p.trC-b*sum(p.lamC))/(p.G*p.n_ctrl_online)
        W=np.where(eng>0,np.clip(1-noise/np.maximum(eng,1e-15),0,1),0)
        lookup=(y.cumsum(1)/cnt[:,:,None])*W[:,:,None]
        scores=lookup[np.arange(n),A+9]
        if ref is None:
            ref=e.reference_from_npz(root/cache/src/'genes_reference.npz')
            assert (ref.query_ids,ref.candidate_ids)==(p.query_ids,p.candidate_ids)
            truth=e.bidirectional_memberships(ref.readouts,25,p.eligibility)
            effect=np.stack((ref.readouts.T,-ref.readouts.T),axis=1)/np.sqrt(p.ctrl_variance[:,None,None])
        p25=fast_p25(scores,p.eligibility,truth)
        response=fast_p25(scores,p.eligibility,effect)
        assert abs(p25[0]-z.p_at_25)<1e-11 and abs(response[0]-z.response_utility)<1e-11
        if rep==0:
            direct=fixed_scores(e,p,[s[:10+i] for s,i in zip(order,A[1])],b)
            assert np.max(np.abs(direct-scores[1]))<1e-9
            hit=e.bidirectional_memberships(direct,25,p.eligibility)
            assert abs(np.sum(hit*truth)/(100*25)-p25[1])<1e-11
            assert abs(np.sum(hit*effect)/(100*25)-response[1])<1e-11
        rows.append([pid,src,rep,100*(p25[0]-p25[1:].mean()),response[0]-response[1:].mean()])
    print(pid,src,num,flush=True)
    return rows
if __name__=='__main__':
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as t:
        root=Path(t)
        runpy.run_path(str(D/'run.py'))['restore'](root)
        with ProcessPoolExecutor(int(os.environ.get('PERTRANK_DEPTH_WORKERS', '3'))) as exe:
            rec=[x for group in exe.map(process,[(root,pi,si) for pi in range(2) for si in range(4)]) for x in group]
    df=pd.DataFrame(rec,columns=['panel','source','repeat','CF_minus_shuffle_pp','CF_minus_shuffle_SD'])
    df.to_csv(out/'paired_inputs.csv',index=False)
    summary=[]
    for k,x in df.groupby('panel'):
        x=x.sort_values(['source','repeat'])
        m=x.iloc[:,3:].to_numpy().reshape(4,-1,2)
        n=m.shape[1]
        ii=np.random.default_rng(2026121537).integers(n,size=(4,10000,n))
        boot=np.mean([m[j][ii[j]].mean(1) for j in range(4)],axis=0)
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,col in enumerate(df.columns[3:]):
            summary.append(dict(panel=k,metric=col,point=m[:,:,j].mean(),low=lo[j],high=hi[j],**x.groupby('source')[col].mean().to_dict()))
    tab=pd.DataFrame(summary)
    tab.to_csv(out/'conditional_checks.csv',index=False)
    print(tab.to_string(index=False))
