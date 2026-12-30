"""Pooled winners over every strictly increasing rescaling of one finite menu.
Call witness(order,groups,target) for a vector of rescaled command costs or None.
Requires distinct scores and a permutation in strictly increasing cost order.
"""
import numpy as np
from scipy.optimize import linprog

def witness(order,groups,target):
    z=np.asarray(groups);p=np.asarray(order)
    if (z.ndim!=1 or not len(z) or z.dtype.kind not in 'iu' or p.shape!=z.shape or
        p.dtype.kind not in 'iu' or not np.array_equal(np.sort(p),np.arange(len(p))) or
        not np.array_equal(np.unique(z),np.arange(len(np.unique(z))))):
        raise ValueError('Use integer class IDs 0..k-1 and one permutation of command indices')
    k=len(np.unique(z))
    if not isinstance(target,(int,np.integer)) or not 0<=target<k:
        raise ValueError('Invalid class')
    if k==1: return np.argsort(p).astype(float)
    occurrence=z[p][None]==np.arange(k)[:,None]
    F=occurrence.cumsum(1)[:,:-1]/occurrence.sum(1)[:,None]
    A=F[target]-np.delete(F,target,axis=0)
    # Any single dominating rival suffices for exclusion.
    if (A.max(1)<=0).any():return None
    n=len(z)-1
    # Strict homogeneous inequalities become >=1 by rescaling the gap vector.
    if (A.min(0)>0).any():
        v=np.ones(n)
        i=A.min(0).argmax()
        v[i]+= (n+1)/A[:,i].min()
    else:
        sol=linprog(np.ones(n),A_ub=-A,b_ub=-np.ones(k-1),bounds=(1,None),method='highs')
        if not sol.success:
            # Check the alternative explicitly, a mixture of rivals dominating target.
            dual=linprog(np.zeros(k-1),A_ub=A.T,b_ub=np.zeros(n),
                         A_eq=np.ones((1,k-1)),b_eq=[1],bounds=(0,None),method='highs')
            if not dual.success or (A.T@dual.x).max()>1e-9:
                raise ArithmeticError('Unresolved ordinal test')
            return None
        v=sol.x
    if v.min()<1-1e-8 or (A@v).min()<1-1e-8:raise ArithmeticError('Bad ordinal witness')
    C=np.empty(len(z));C[p]=np.r_[0,v.cumsum()]
    h=np.array([C[z==j].mean() for j in range(k)])
    if np.min(np.delete(h,target))-h[target]<.99999:raise ArithmeticError('Unstable margins')
    return C
def attainable(order,groups):
    return [j for j in range(len(np.unique(groups))) if witness(order,groups,j) is not None]
