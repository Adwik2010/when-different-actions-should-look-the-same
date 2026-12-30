"""NumPy audit of all panels, matches, forecast distances, decisions and tables."""
import os
for name in ('OPENBLAS','MKL','OMP'):
    os.environ[name + '_NUM_THREADS'] = '1'
import csv
import json
import numpy as np
from design import (HERE, ARCH, ARMS, RULES, START, FILES, lock, exclusions,
                    draw, wall_key, assignment, digest)


def tick_table(panel,seen):
    """Independently simulate each tick and enumerate all shortest goals."""
    targets, moving = [], []
    tables = np.zeros((128,100,8),int)
    for i,(w,start) in enumerate(panel['x']):
        key = wall_key(w.astype(bool))
        assert key not in seen
        seen.add(key)
        for cell in np.flatnonzero(w == 0):
            for a,delta in enumerate((-10,10,-1,1)*2):
                p = int(cell)
                for _ in range(1+a//4):
                    if w[p+delta]:
                        break
                    p += delta
                tables[i,cell,a] = p
        s = start.argmax()
        assert w[s] == 0 and start.sum()==1
        p = tables[i,s]
        repeated = [a for a in range(4) if p[a]==p[a+4] and p[a]!=s]
        assert len(repeated)>=2
        moving.extend((i,d) for d in repeated)
        y = tables[i,p]
        z = tables[i,y]
        third = sorted(set(z.flat) - set(y.flat) - set(p) - {s})
        assert len(third)>=2
        targets.extend((i,g) for g in third)
    np.testing.assert_array_equal(moving,panel['moving'])
    np.testing.assert_array_equal(targets,np.column_stack((panel['layout'],panel['goal'])))
    return tables


def one_step(panel,weight):
    """Compute independent one-step forecasts in double precision."""
    x = panel['x'].astype(float)
    z = x.reshape(-1,2,10,10).transpose(0,2,3,1)
    shared = 'scale' in weight
    layers = ['trunk.0','trunk.2'] if shared else ['net.0','net.2','net.4','net.6']
    for layer in layers:
        w = weight[layer+'.weight'].transpose(2,3,1,0).astype(float)
        if w.shape[0]==3:
            z = np.pad(z,((0,0),(1,1),(1,1),(0,0)))
            z = np.lib.stride_tricks.sliding_window_view(z,(3,3),axis=(1,2))
            z = z.transpose(0,1,2,4,5,3)
        z = z.reshape(len(x),100,-1) @ w.reshape(-1,w.shape[-1]) + weight[layer+'.bias']
        if layer != 'net.6':
            z = np.maximum(z,0)
        z = z.reshape(len(x),10,10,-1)
    z = z.reshape(len(x),100,-1)
    if shared:
        z = np.maximum(z[:,None] * weight['scale'][:,None] + weight['shift'][:,None],0)
        pred = (z @ weight['projection.weight'].T + weight['projection.bias'])[...,0]
    else:
        pred = z.transpose(0,2,1)
    sid,d = panel['moving'].T
    # The same observed image is added to both residuals.
    return ((pred[sid,d]-pred[sid,d+4])**2).sum(-1)


def decisions(panel,tables,rules):
    row = panel['layout']
    pos = panel['position']
    assert pos.shape==(2,12,2,len(rules),len(row),3)
    state = np.broadcast_to(panel['x'][row,1].argmax(1),pos.shape[:-1])
    costs = panel['cost_values']
    assert np.isfinite(costs).all()
    for t in range(3):
        dest = tables[row,state]
        ranks = panel['order'][...,t,:]
        assert (np.sort(ranks,axis=-1)==np.arange(8)).all()
        # Establish tie priority without the original lexicographic sort.
        priority = np.zeros_like(dest)
        for k in range(8):
            priority[...,k] = k
            for earlier in range(k-1,-1,-1):
                priority[...,k][dest[...,k]==dest[...,earlier]] = earlier
        ids = panel['cost_rows'][...,t]
        cost = costs[ids]
        ordered = np.take_along_axis(cost,ranks,axis=-1)
        tie = np.take_along_axis(8*priority+np.arange(8),ranks,axis=-1)
        diff = np.diff(ordered,axis=-1)
        assert ((diff>0) | ((diff==0) & (np.diff(tie,axis=-1)>0))).all()
        which = np.argsort(ranks,axis=-1)
        for j,rule in enumerate(rules):
            for earlier in range(j):
                same = state[:,:,:,j]==state[:,:,:,earlier]
                assert (ids[:,:,:,j][same]==ids[:,:,:,earlier][same]).all()
            if rule=='full' or (t>0 and rule.startswith('initial')):
                continue
            for a in range(4):
                p = dest[:,:,:,j,:,a]
                drop = p==dest[:,:,:,j,:,a+4]
                if rule.startswith('initial'):
                    drop &= p!=state[:,:,:,j]
                removed = a+4 if rule.endswith('step') else a
                which[:,:,:,j,:,removed][drop] = 8
        chosen = which.argmin(-1)
        np.testing.assert_array_equal(chosen,panel['action'][...,t])
        state = np.take_along_axis(dest,chosen[...,None],axis=-1)[...,0]
        np.testing.assert_array_equal(state,pos[...,t])
    if len(rules)>1:
        for j in [3,4]:
            same_first = pos[:,:,:,0,:,0]==pos[:,:,:,j,:,0]
            assert (pos[:,:,:,0][same_first]==pos[:,:,:,j][same_first]).all()


def independent_pairs(records,name):
    """Iterate recovery fits, retaining the best partial assignment for each set of bases."""
    h = records[name]['hits']
    available = list(map(int,h['base']))
    states = {0:(0,[])}
    for recovery, hits in h['recover'].items():
        new = dict(states)
        for i,base in enumerate(available):
            gap = abs(h['base'][str(base)] - hits)
            if gap*20 > records['validation_goals']:
                continue
            bit = 1 << i
            for used,(total,pairs) in states.items():
                if used & bit:
                    continue
                candidate = (total+gap,sorted(pairs+[[base,int(recovery)]]))
                if used|bit not in new or candidate < new[used|bit]:
                    new[used|bit] = candidate
        states = new
    best = min((-len(p),cost,p) for cost,p in states.values())[2]
    assert best==records[name]['pairs']


def counts(test):
    """Independent contingency tables from final cells for every fit and analysis."""
    result = json.loads((HERE/'results.json').read_text())
    with (HERE/'fits.csv').open(newline='') as f:
        rows = {(r['architecture'],int(r['seed']),r['arm'],r['rule']): r for r in csv.DictReader(f)}
    assert len(rows)==192
    for a,name in enumerate(ARCH):
        for sample in ('matched','original'):
            summary = result[name][sample]
            if not summary:
                continue
            first = START[a]
            expected = (json.loads((HERE/'matches.json').read_text())[name]['pairs'] if sample=='matched'
                       else [[s,s] for s in range(first,first+12)])
            assert summary['pairs']==expected
            for j,rule in enumerate(RULES[1:],1):
                total = []
                for k,arm in enumerate(ARMS):
                    group = []
                    for pair in expected:
                        seed = pair[k]
                        final = test['position'][a,seed-first,k,:,:,-1]
                        hit = (final==test['goal']).astype(int)
                        cells = np.bincount(2*hit[0]+hit[j],minlength=4)
                        counts_by_fit = rows[name,seed,arm,rule]
                        for key,v in zip(('kept_miss','rescue','loss','kept_hit'),cells):
                            assert int(counts_by_fit[key])==v
                        group.append(cells)
                    miss,rescue,loss,hit = np.sum(group,axis=0)
                    row = summary[rule][arm]
                    expected_counts = dict(full=hit+loss,filtered=hit+rescue,rescue=rescue,loss=loss,
                                change=rescue+loss,net=rescue-loss,kept_hit=hit,kept_miss=miss)
                    assert all(row[key]==value for key,value in expected_counts.items())
                    total.append(rescue+loss)
                assert summary[rule]['contrast']['change']['total']==total[1]-total[0]


def main():
    plan = lock()
    seen = exclusions()
    print('Previous wall patterns',len(seen))
    worst = 0
    for split,seed,rules in [('validation',786421,RULES[:1]),('test',786422,RULES)]:
        with np.load(HERE/(split+'.npz')) as f:
            d = dict(f)
        for key,value in dict(**draw(seed,128,seen.copy(),3),plan_sha256=plan,
                              architectures=ARCH,arms=ARMS,rules=rules).items():
            np.testing.assert_array_equal(d[key],value,err_msg=key)
        tables = tick_table(d,seen)
        decisions(d,tables,rules)
        for path,actual in zip(FILES,d['separation'].reshape(48,-1),strict=True):
            with np.load(HERE/path) as weight:
                predicted = one_step(d,dict(weight))
            np.testing.assert_allclose(actual,predicted,atol=3e-6,rtol=1e-4)
            worst = max(worst,float(abs(actual-predicted).max()))
        if split=='validation':
            records = assignment(d)
            assert digest('matches.json')==(HERE/'matches.sha256').read_text().split()[0]
            assert records==json.loads((HERE/'matches.json').read_text())
            for name in ARCH:
                independent_pairs(records,name)
        else:
            counts(d)
        print(split,len(d['goal']),'goals and',d['position'].size,'decisions verified.')
    print('Largest absolute discrepancy in squared one-step separation',worst)
    from summarize import TABLES, summarize, save_or_verify
    for name,data in zip(TABLES,summarize(),strict=True):
        save_or_verify(name,data,False)
    print('All summaries verified.')


if __name__ == '__main__':
    main()
