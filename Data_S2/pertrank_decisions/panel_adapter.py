"""Convert aligned, normalized cell matrices to the common online representation."""
import numpy as np

if __package__:
    from .pertrank_model import OnlinePanel, _freeze, _ids, _integer, _mask
else:
    from pertrank_model import OnlinePanel, _freeze, _ids, _integer, _mask


def panel_from_cells(cells, online_controls, geometry_controls, *, candidate_ids,
                     query_ids, readout_map, weight_features, eligibility,
                     n_directions=5, programs=False, dataset="new_panel"):
    """Build online data, not a fit. Arrays must share the same normalized feature axis.

    cells: candidates x online cells x features; control sets: cells x features.
    readout_map: features x queries. Its columns may be gene indicators or
    prespecified gene weights. weight_features: unique indices for geometry.
    The caller defines cell roles, enforces split disjointness and chooses units.
    """
    x,on,geo = (np.asarray(a, dtype=float) for a in (cells,online_controls,geometry_controls))
    if x.ndim!=3 or min(x.shape)<1 or min(on.ndim,geo.ndim)!=2 or max(on.ndim,geo.ndim)!=2:
        raise ValueError("Use a three-axis cell tensor and two control matrices")
    n,m,f=x.shape
    if m<2 or on.shape[1]!=f or geo.shape[1]!=f or len(on)<2 or len(geo)<2:
        raise ValueError("Require aligned features and at least two cells per role")
    if np.shares_memory(on,geo) or np.shares_memory(x,on) or np.shares_memory(x,geo):
        raise ValueError("Overlapping cell roles")
    w, r = np.asarray(weight_features), np.asarray(readout_map,dtype=float)
    if (w.ndim!=1 or w.dtype.kind not in 'iu' or not len(w) or len(np.unique(w))!=len(w)
            or np.any(w<0) or np.any(w>=f)):
        raise ValueError("Use distinct weight feature indices")
    if r.ndim!=2 or r.shape[0]!=f or not r.shape[1]:
        raise ValueError("readout_map must be features x queries")
    if not all(np.isfinite(a).all() for a in (x,on,geo,r)):
        raise ValueError("Cell inputs and query coefficients must be finite")
    q = r.shape[1]
    ids, queries = _ids(candidate_ids,n,"candidate_ids"), _ids(query_ids,q,"query_ids")
    mask = _mask(eligibility,n,q,1)
    rank = _integer(n_directions,"n_directions",1)
    if rank>min(len(w),len(geo)-1):
        raise ValueError("Too many control directions")
    # Work in the selected weight space only; do not truncate the readout map.
    centered = geo[:,w]-geo[:,w].mean(axis=0)
    cov = centered.T @ centered/(len(geo)-1)
    eigenvalues,basis = np.linalg.eigh(cov)
    top = np.argsort(eigenvalues)[::-1][:rank]
    if eigenvalues[top[-1]] <= np.finfo(float).eps * len(w) * eigenvalues[top[0]]:
        raise ValueError("Geometry control covariance is rank-deficient; request fewer directions")
    profile = x[:,:,w]-on[:,w].mean(axis=0)
    # Computing per-cell program variance preserves cross-gene covariances.
    readout_controls = on @ r
    variance = readout_controls.var(axis=0,ddof=1)
    if not np.all(variance>0):
        raise ValueError("Each query needs positive variance in the online controls")
    return OnlinePanel(dataset,"programs" if programs else "genes",
        _freeze(profile @ profile.swapaxes(1,2)), _freeze(profile @ basis[:,top]),
        _freeze(x @ r - readout_controls.mean(axis=0)), _freeze(variance),
        float(np.trace(cov)), _freeze(eigenvalues[top]), len(on), len(w), ids, queries, mask,
        "direct_per_cell_program_scores" if programs else "direct_per_cell_gene_variance",
        {"scope":"user_supplied_online_data"})
