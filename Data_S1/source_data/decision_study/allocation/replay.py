"""Same-budget allocation experiments. See protocol.md. No holdout outcomes in policies."""
import argparse, hashlib, os, sys, json, tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode=True
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import pandas as pd
from scipy.special import ndtr

ARMS=['Uniform','Random','Magnitude','Uncertainty','Reliability','No-position','No-proximity','BA']
PRIMARY=ARMS[4:7]
HERE=Path(__file__).resolve().parent
K=25
def ident(x):return hashlib.sha256(('PR36|'+x).encode()).hexdigest()
def grouped(panel,width):
    ix=range(len(panel.query_ids))
    if width==5: ix=sorted(ix,key=lambda i:ident(panel.query_ids[i]))
    return np.array(ix).reshape(-1,width)

def factors(p,pil,w,b):
    y,v=pil.readout_mean,pil.readout_variance
    elig=p.eligibility
    def err(depth):return np.sqrt(np.maximum(v/depth+p.ctrl_variance/p.n_ctrl_online,1e-10))
    se=err(10)
    D=np.maximum(0,se-err(10+b))
    s=w[:,None]*y
    scale=np.maximum(w[:,None]*se,.08*se)
    z=[]
    for sign in (1,-1):
        r=np.sort(np.where(elig,sign*s,-np.inf),axis=0)
        z.append((sign*s-(r[-K]+r[-K-1])*.5)/scale)
    z=np.stack(z)
    side=0.5*ndtr(z)
    return np.stack([abs(y),D,np.zeros_like(y),D,(side*D).max(0),
                     ((ndtr(-abs(z))+side)*D).max(0)])*elig

def directed(e,p,parts,w,ix,active,cap):
    n=len(w)
    # Sum in panel order as in the reference implementation.
    values=np.zeros((6,len(ix),n))
    for q in ix.T:
        values+=parts[:,:,q].transpose(0,2,1)
    values[2]=w
    values[3:]/=values[3:].mean(axis=2,keepdims=True)+1e-12
    values[3:]*=(.25+.75*w)
    eligible=p.eligibility[:,ix].any(axis=2).T
    values[:,~eligible]=-np.inf
    order=np.lexsort((np.broadcast_to(np.asarray(p.candidate_ids,dtype=str),values.shape),-values),axis=-1)
    sorted_vals=np.take_along_axis(values,order,axis=-1)
    tied=sorted_vals[:,:,active-1]==sorted_vals[:,:,active]
    base,rem=divmod(20*n,active)
    depth=np.zeros(values.shape,dtype=int)
    np.put_along_axis(depth,order[:,:,:active],base+(np.arange(active)<rem),axis=2)
    assert depth.max()<=cap and (depth.sum(2)==20*n).all() and not np.any(depth[:,~eligible])
    overlap=((depth>0)&(depth[-1]>0)).sum(2)/active
    return depth,overlap,tied

def experiment(job):
    src,d2,pi,si=job
    sys.path[:0]=[str(src/'engine'),str(d2/'analysis')]
    import fixed_target_engine as e
    import assignment as a
    pid,cache,loc,nrep=a.PANELS[pi]
    ds=a.SOURCES[si]
    p=e.online_from_npz(src/cache/ds/'genes_online.npz')
    p.validate(K)
    n,pool,nq=p.readouts.shape
    assert nq==50
    where=src/loc/(ds+'__genes__b30')
    cals=json.loads((where/'calibration.json').read_text())
    assert len(cals)==nrep
    rec=pd.read_csv(where/'results.csv').set_index(['repeat','method'])
    old=pd.read_csv(HERE.parents[1]/'assignment'/'assignment_repeats.csv').set_index(['panel','source','repeat'])
    active=max(round(.4*n),K+5)
    groups={q:grouped(p,q) for q in [50,5,1]}
    names=[[pid,int(i+1),p.query_ids[j]] for i,ix in enumerate(groups[5]) for j in ix]
    rows=[]; ref=None
    for cal in cals:
        rep,beta=cal['repeat'],cal['beta']
        orig,table,idx=a.prepare_scores(e,p,cal,pi,si)
        rng=np.random.default_rng(cal['seed'])
        order=np.array([rng.permutation(pool) for j in range(n)])
        assert e.array_hash(order)==cal['sample_hash']
        pil=e.stats_from_subsets(p,order[:,:10])
        w=e.compute_pertrank_weights(pil,p,beta)
        parts=factors(p,pil,w,min(round(20*n/active),pool-10))
        distinct=np.unique(orig)
        archived=old.loc[(pid,ds,rep)]
        assert archived.maps_sha256==e.array_hash(orig[2:]) and archived.maps==128
        scores=table[idx[:2],np.arange(n)]
        for kk,arm in enumerate(('BA_GeomA_GeomS','Unif_PR_samepilot')):
            audit=rec.loc[(rep,arm)]
            assert e.array_hash(orig[kk])==audit.allocation_hash and e.array_hash(scores[kk])==audit.prediction_hash
            assert float(audit.beta_score)==beta
        for width,ix in groups.items():
            depth,ov,ties=directed(e,p,parts,w,ix,active,pool-10)
            assert (np.sort(depth,axis=2)==np.sort(orig[0])).all()
            if width==50:assert np.array_equal(depth[-1,0],orig[0])
            # Evaluate a gene using only its group's assignments; prefixes cached per candidate and depth.
            gene_map=np.argsort(ix.ravel())//width
            choice=np.searchsorted(distinct,depth[:,gene_map])
            pred=table[choice,np.arange(n),np.arange(nq)[:,None]].transpose(0,2,1)
            if ref is None:
                ref=e.reference_from_npz(src/cache/ds/'genes_reference.npz')
                assert ref.candidate_ids==p.candidate_ids and ref.query_ids==p.query_ids
                ref_pi=e.bidirectional_memberships(ref.readouts,K,p.eligibility)
            vals=a.fast_p25(pred,p.eligibility,ref_pi)
            if rep==0:
                for h in (0,2,4,5):
                    sub=[v[:10+x] for v,x in zip(order,depth[h,0])]
                    direct=a.fixed_scores(e,p,sub,beta)
                    assert np.array_equal(pred[h][:,ix[0]],direct[:,ix[0]])
                    assert abs(e.expected_bidirectional_p_at_k(pred[h],ref.readouts,K,p.eligibility)-vals[h])<1e-12
            if width==50:
                assert abs(vals[-1]-archived.guided_p25)<1e-12
                assert abs(a.fast_p25(scores[1:],p.eligibility,ref_pi)[0]-archived.uniform_p25)<1e-12
                if rep==0:
                    rand=np.concatenate([a.fast_p25(table[sub,np.arange(n)],p.eligibility,ref_pi) for sub in np.array_split(idx[2:],16)])
                    assert abs(rand.mean()-archived.permuted_p25)<1e-12
            for k,arm in enumerate(ARMS):
                rows.append(dict(panel=pid,source=ds,repeat=rep,width=width,arm=arm,
                    p25=([archived.uniform_p25,archived.permuted_p25]+list(vals))[k],
                    active=n if k==0 else active,beta=beta,
                    overlap_with_BA=ov[k-2].mean() if k>1 else None,
                    tied_recipient_cutoff=ties[k-2].mean() if k>1 else None,
                    allocation_hash=e.array_hash(depth[k-2]) if k>1 else (archived.maps_sha256 if k==1 else e.array_hash(orig[1]))))
    print(pid,ds,nrep,'paired inputs verified',flush=True)
    return rows,names

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without Python optimization to retain all checks.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_s2',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    d2=args.data_s2.resolve()
    sys.path.insert(0,str(d2))
    from run import restore
    assert hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()=='a4b2fcf32c41cd8a8668d68fe165c721c83d1cc96365969f7d8d09aa1b8ace57'
    args.output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        restore(Path(tmp))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            data=list(pool.map(experiment,[(Path(tmp),d2,i,j) for i in range(2) for j in range(4)]))
    for i in (0,4):assert all(v[1]==data[i][1] for v in data[i:i+4])
    pd.DataFrame(data[0][1]+data[4][1],columns=['panel','group_of_five','gene']).to_csv(args.output/'groups.csv',index=False)
    scores=pd.DataFrame([r for z,_ in data for r in z])
    assert len(scores)==384*3*8
    scores.to_csv(args.output/'inputs.csv',index=False,float_format='%.15g')
    from summarize import summarize
    summarize(scores,args.output)

