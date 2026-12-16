"""Expected shortlist membership and index matching for the independent RNA benchmark."""
import numpy as np

K = 10

def membership(y, own):
    y = np.asarray(y,dtype=float)
    assert y.ndim == 2 and y.shape == own.shape and np.isfinite(y).all()
    s = np.concatenate([y,-y],axis=0)
    mask = np.concatenate([own,own],axis=0)
    assert np.all(s.shape[1]-mask.sum(1) >= K)
    s[mask] = -np.inf
    threshold = np.partition(s,s.shape[1]-K,axis=1)[:,-K,None]
    above, tie = s>threshold, s==threshold
    p = above.astype(float)+tie*((K-above.sum(1))/tie.sum(1))[:,None]
    assert np.allclose(p.sum(1),K,rtol=0,atol=1e-12) and not p[mask].any()
    return p

def ordered_indices(have, want):
    h = np.asarray(have).astype(str); w = np.asarray(want).astype(str)
    assert len(set(h))==len(h) and len(set(w))==len(w)
    m = {v:i for i,v in enumerate(h)}
    assert set(w)<=set(h), list(set(w)-set(h))[:10]
    return np.array([m[x] for x in w],int)

