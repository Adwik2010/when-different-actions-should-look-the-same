"""End-to-end audit of a fixed-score finite-horizon tree. Python and NumPy.
Each observation is {'scores':[...], 'groups':[...], 'children':[...]}.
Child j represents physical choice j. Leaves are bool successes. Group IDs
are numbered in tie-priority order. Costs are fixed after suffix minimization.
The optional ordinal check uses SciPy and requires strict costs at all menus.
"""
import numpy as np
if __package__:
    from .physical import mean_costs,backup
    from .removal import deletions,witness
else:
    from physical import mean_costs,backup
    from removal import deletions,witness

def from_traces(traces):
    """Group identical, complete, hashable physical histories. Preserve first occurrence."""
    d={}
    return [d.setdefault(t,len(d)) for t in traces]

def audit(tree, *, ordinal=False):
    """Return paired outcomes, sharp bounds and minimal hit/miss deletion witnesses.
    The path field is a list of (group,removed-command-indices) at observed nodes.
    Fixed policy follows a node-specific boolean keep mask, defaulting to
    the first original command in each group. Every group must survive.
    """
    def node(n):
        if isinstance(n,(bool,np.bool_)):
            y=bool(n)
            r=dict(full=y,pooled=y,fixed=y,mean_shift_to_hit=0. if y else np.inf,
                deletions_to_hit=0 if y else np.inf,deletions_to_miss=np.inf if y else 0,
                hit_path=[] if y else None,miss_path=None if y else [])
            if ordinal:r['ordinal_can_guarantee_hit']=y
            return r
        s=np.asarray(n['scores'],float);z=np.asarray(n['groups'])
        if s.ndim!=1:raise ValueError('Use one vector at each node')
        h=mean_costs(s,z)
        if len(n['children'])!=len(h):raise ValueError('One child per physical group')
        local=deletions(s,z)
        reps=[np.flatnonzero(z==i)[0] for i in range(len(h))]
        mask=np.zeros(len(s),dtype=bool)
        mask[reps]=True
        keep=np.asarray(n.get('keep',mask))
        if keep.shape!=s.shape or keep.dtype.kind!='b':
            raise ValueError('Supply one boolean per command')
        if len(np.unique(z[keep]))!=len(h):
            raise ValueError('Retain at least one representative of every physical group')
        winner=min((s[i],z[i],i) for i in np.flatnonzero(keep))
        a=dict(full=int(local.argmin()),pooled=int(h.argmin()),fixed=int(winner[1]))
        children=[node(q) for q in n['children']]
        r={rule:children[group][rule] for rule,group in a.items()}
        r['first_choices']=a
        r['attainable_groups']=np.nonzero(np.isfinite(local))[0].tolist()
        r['mean_shift_to_hit']=float(backup(h,[ch['mean_shift_to_hit'] for ch in children])[0])
        for mark in ['hit','miss']:
            key='deletions_to_'+mark
            costs=local+np.array([q[key] for q in children])
            k=int(costs.argmin())
            r[key]=int(costs[k]) if np.isfinite(costs[k]) else np.inf
            path=mark+'_path'
            r[path]=None if np.isinf(r[key]) else [(k,witness(s,z,k).tolist())]+children[k][path]
        if ordinal:
            if np.unique(s).size!=s.size: raise ValueError('Ordinal test requires strict command costs')
            if __package__:
                from .ordinal import attainable
            else:
                from ordinal import attainable
            Js=attainable(np.argsort(s),z)
            r['ordinal_groups']=Js
            r['ordinal_can_guarantee_hit']=any(children[j]['ordinal_can_guarantee_hit'] for j in Js)
        return r
    r=node(tree)
    r['worst']=bool(np.isinf(r['deletions_to_miss']))
    r['best']=bool(np.isfinite(r['deletions_to_hit']))
    r['flip']=r['worst']!=r['best']
    r['removals_to_flip']=r['deletions_to_'+('miss' if r['full'] else 'hit')]
    return r

if __name__=='__main__':
    from pprint import pprint
    menu={'scores':[1,7,3], 'groups':from_traces(['hold','hold','right']),
          'children':[False,True]}
    pprint(audit(menu,ordinal=True))
