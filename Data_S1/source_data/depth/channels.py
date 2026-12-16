"""Follow-up diagnostic: hold allocation fixed and vary scoring. Not a new fitted model.
python -B channels.py path/to/Data_S2 NEW_OUTPUT_DIR
"""
from pathlib import Path
import sys,os,json,tempfile,runpy
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pertrank_decisions.engine import fixed_target_engine as e
D=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(D/'analysis'))
from assignment import PANELS,SOURCES,fast_p25
assert __debug__

def parts(s,p,b):
    n=s.counts
    a=s.m2-b*(s.projection_mean**2).sum(axis=1)/p.G
    T=s.vbar-b*s.projection_variance.sum(axis=1)/p.G
    c=(p.trC-b*np.sum(p.lamC))/(p.G*p.n_ctrl_online)
    N=T/n+c
    assert np.min(T)>0 and np.min(N)>0 and np.min(a)>1e-15
    S=np.maximum(a-N,0)
    def w(m):return S/(S+T/m+c)
    assert np.max(abs(w(n)-e.compute_pertrank_weights(s,p,b)))<1e-10
    return w,a,N
def membership(y,p):
    z=np.where(p.eligibility.T[:,None,:], np.stack([y.T,-y.T],axis=1), -np.inf)
    cut=np.partition(z,-25,axis=-1)[:,:,-25,None]
    over=z>cut;tie=z==cut
    return over+tie*((25-over.sum(-1,keepdims=True))/tie.sum(-1,keepdims=True))
def run(job):
    root,pi,si=job
    src=SOURCES[si];pid,cache,loc,num=PANELS[pi]
    p=e.online_from_npz(root/cache/src/'genes_online.npz')
    n,B,q=p.readouts.shape
    p.validate(25)
    folder=root/loc/(src+'__genes__b30')
    cals=json.loads((folder/'calibration.json').read_text())
    assert len(cals)==num
    rows=[];ref=None;groups=[]
    for cal in cals:
        rep,b=cal['repeat'],cal['beta']
        rng=np.random.default_rng(cal['seed'])
        order=np.array([rng.permutation(B) for _ in range(n)])
        assert e.array_hash(order)==cal['sample_hash']
        def moments(a):return e.stats_from_subsets(p,[prefix[:10+d] for prefix,d in zip(order,a)])
        pil=moments(np.zeros(n,dtype=int))
        W,aM,nM=parts(pil,p,b);Wi,aI,nI=parts(pil,p,0.)
        w=W(10)
        cap=B-10;m=round(.45*n);L=n*20
        U=e.compute_boundary_acquisition(pil,e.compute_pertrank_weights(pil,p,b),p,min(round(L/round(.4*n)),cap),25,.5)
        def even(x,m):return e.balanced_active_allocation(x,L,m,cap,p.candidate_ids)
        E=even(U,m);F=e.capped_fractional_allocation(U,L,cap,p.candidate_ids,.45,8)
        assert np.array_equal(E>0,F>0) and E.sum()==F.sum()==L and (E>0).sum()==m
        add={'E':E,'F':F}
        scores={}
        for k,r in [('II',aI/nI),('IM',aI/nM),('MI',aM/nI),('MM',aM/nM)]:
            act=even(r,round(.4*n))
            if k in ['II','MM']:
                assert np.array_equal(act,even(e.compute_pertrank_weights(pil,p,0. if k=='II' else b),round(.4*n)))
            su=moments(act)
            scores[k]=su.readout_mean*e.compute_pertrank_weights(su,p,b)[:,None]
        for data in 'EF':
            s=moments(add[data])
            ws,_,_=parts(s,p,b)
            scores['raw'+data]=s.readout_mean
            scores['pilotW'+data]=s.readout_mean*w[:,None]
            scores['euclid'+data]=s.readout_mean*e.compute_pertrank_weights(s,p,0.)[:,None]
            for count in 'EF':
                depth=10+add[count]
                scores[data+count]=s.readout_mean*ws(depth)[:,None]
                scores['pilot'+count]=pil.readout_mean*W(depth)[:,None]
                scores['virtualW'+data+count]=s.readout_mean*W(depth)[:,None]
        if ref is None:
            ref=e.reference_from_npz(root/cache/src/'genes_reference.npz')
            assert (ref.query_ids,ref.candidate_ids)==(p.query_ids,p.candidate_ids)
            truth=e.bidirectional_memberships(ref.readouts,25,p.eligibility)
            effect=np.stack((ref.readouts.T,-ref.readouts.T),axis=1)/np.sqrt(p.ctrl_variance[:,None,None])
        y=np.stack(list(scores.values()))
        prec=fast_p25(y,p.eligibility,truth)
        resp=fast_p25(y,p.eligibility,effect)
        for i,k in enumerate(scores):rows.append((pid,src,rep,k,100*prec[i],resp[i]))
        for name,x0,x1 in [('raw','rawE','rawF'),('euclid','euclidE','euclidF'),('geometry','EE','FF')]:
            h0=membership(scores[x0],p);h1=membership(scores[x1],p)
            assert np.abs(np.mean((h1*truth).sum(-1)/25)-prec[list(scores).index(x1)])<1e-10
            step=h1-h0
            for g,mask in [('less',F<E),('more',F>E),('equal',F==E)]:
                d=step[:,:,mask]; pos=d.clip(min=0);neg=(-d).clip(min=0)
                tot=lambda v:v.sum(axis=-1).mean()
                groups.append((pid,src,rep,name,g,mask.sum(),tot(d),tot(pos),tot(neg),tot(pos*truth[:,:,mask]),tot(neg*truth[:,:,mask]),tot(d*truth[:,:,mask])*4,tot(d*effect[:,:,mask])/25))
    return rows,groups


if __name__=='__main__':
    out=Path(sys.argv[2])
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as t:
        root=Path(t)
        runpy.run_path(str(D/'run.py'))['restore'](root)
        with ProcessPoolExecutor(int(os.environ.get('PERTRANK_DEPTH_WORKERS', '3'))) as exe:
            blocks=list(exe.map(run,[(root,pi,si) for pi in range(2) for si in range(4)]))
    df=pd.DataFrame([x for grp,inf in blocks for x in grp],columns=['panel','source','repeat','arm','pp','SD'])
    g=pd.DataFrame([x for grp,inf in blocks for x in inf],columns=['panel','source','repeat','score','group','n','net_seats','in','out','in_hits','out_hits','delta_pp','delta_SD'])
    df.to_csv(out/'inputs.csv',index=False)
    g.to_csv(out/'groups.csv',index=False)
    t=g.drop(columns=['source','repeat']).groupby(['panel','score','group']).mean()
    t['hit_in']=t.in_hits/t['in']; t['hit_out']=t.out_hits/t.out
    t.to_csv(out/'groups_mean.csv')
    print(t.round(4).to_string())

