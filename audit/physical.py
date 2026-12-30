"""Observed-node lower bounds for worst-case removal. Public functions use NumPy only."""
import numpy as np
def mean_costs(scores,groups):
    """Scores have last axis command; groups is one nonnegative integer per command, numbered 0..K-1."""
    s=np.asarray(scores,float);a=np.asarray(groups)
    if s.ndim<1 or a.ndim!=1 or not len(a) or s.shape[-1]!=len(a) or not np.isfinite(s).all():raise ValueError('Check scores and lengths')
    ids=np.unique(a)
    if a.dtype.kind not in 'iu' or not np.array_equal(ids,np.arange(len(ids))):raise ValueError('Use consecutive zero-based integers')
    return np.stack([s[...,a==k].mean(-1) for k in ids],axis=-1)
def regret(means):
    """Half-gaps of all physical choices. A uniform budget applies to full-group mean costs."""
    x=np.asarray(means,float)
    if x.ndim<1 or x.shape[-1]==0 or not np.isfinite(x).all():raise ValueError('Invalid class costs')
    return (x-x.min(axis=-1,keepdims=True))/2.
def backup(means,downstream):
    """Optimal shift infimum and first class, given child infima. Terminal failure costs infinity."""
    r=regret(means);d=np.asarray(downstream,float)
    if d.shape!=r.shape or np.isnan(d).any() or (d<0).any():raise ValueError('One nonnegative child budget per physical choice')
    x=np.maximum(r,d)
    return x.min(-1),x.argmin(-1)
def force(scores,groups,target,extra):
    """Unrestricted oracle construction for one query. Return flat commands with strict target winner."""
    h=mean_costs(scores,groups)
    if h.ndim!=1 or not 0<=target<len(h) or not extra>0 or not np.isfinite(extra):raise ValueError('Check target and slack')
    step=regret(h)[target]+extra
    t=h+step;t[target]=h[target]-step
    if not np.all(np.delete(t,target)>t[target]):raise ArithmeticError('Increase numerical slack')
    return t[np.asarray(groups)]
