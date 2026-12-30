"""Minimum deletion counts. Groups are ordered by priority, commands by index."""
import numpy as np
if __package__:
    from .physical import mean_costs
else:
    from physical import mean_costs

def deletions(scores,groups):
    """Minimum legal removals to select each class. Infinity means impossible.
    The last dimension indexes commands on input, physical classes on output.
    Ties are broken by class index, then original command index.
    """
    s=np.asarray(scores,float);z=np.asarray(groups)
    h=mean_costs(s,z)
    order=np.lexsort((np.broadcast_to(z,s.shape),s),axis=-1)
    rank=np.argsort(order,axis=-1)
    indices=[rank[...,z==i] for i in range(h.shape[-1])]
    end=np.minimum.reduce([q.max(-1) for q in indices])
    start=np.stack([q.min(-1) for q in indices],axis=-1)
    return np.where(start<=end[...,None],start,np.inf)

def min_to_terminal(local,children):
    """Fewest deletions across the whole path to a marked leaf. Put 0 on marked leaves, infinity elsewhere."""
    x=np.asarray(local,float);y=np.asarray(children,float)
    if x.shape!=y.shape or x.ndim==0 or not x.shape[-1]:raise ValueError('Match the two arrays by class')
    for q in (x,y):
        if not np.all((q>=0)&(q==np.floor(q))):raise ValueError('Use nonnegative counts or infinity')
    r=x+y
    return r.min(-1),r.argmin(-1)

def witness(scores,groups,target):
    """Return the command indices to remove for one class at one node, or None if impossible."""
    s=np.asarray(scores,float)
    if s.ndim!=1:raise ValueError('Supply one menu')
    n=deletions(s,groups)
    if not isinstance(target,(int,np.integer)) or target<0 or target>=len(n):raise ValueError('Invalid class')
    if not np.isfinite(n[target]):return None
    return np.lexsort((np.asarray(groups),s))[:int(n[target])]
