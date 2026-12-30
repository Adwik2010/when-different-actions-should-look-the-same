"""Reconstruct all reported summaries from paths only. No weights or Torch needed."""
import os
for key in ('OPENBLAS','OMP','MKL'):
    os.environ[key + '_NUM_THREADS'] = '1'
import csv
import io
import json
import sys
import numpy as np
from design import HERE, ARCH, START, ARMS, RULES, digest, match
TABLES = ('results.json','fits.csv','layouts.csv','pairs.csv','pair_layouts.csv')


def panel(split):
    with np.load(HERE/(split+'.npz')) as d:
        return {k:d[k] for k in ('layout','goal','position','separation','moving','attempts')}


def metric_rows(paths, goal, j):
    full = paths[:,0,:,-1] == goal
    new = paths[:,j,:,-1] == goal
    return dict(full=full, filtered=new, rescue=~full & new, loss=full & ~new,
                kept_hit=full & new, kept_miss=~full & ~new,
                change=full != new, net=new.astype(int)-full,
                path=(paths[:,0] != paths[:,j]).any(-1))


def extent(x):
    return [float(np.min(x)),float(np.max(x))] if len(x) else None


def sign_counts(x):
    return [int((x>0).sum()),int((x==0).sum()),int((x<0).sum())]


def contrasts(v, row, pairs, bootstrap):
    # v has axes pair, goal. All instances of one layout move together.
    k, n = v.shape
    counts = np.bincount(row)
    by_layout = np.bincount(row, weights=v.sum(0)).astype(int)
    by_pair = v.sum(1)
    total = int(v.sum())
    leave_row = total - by_layout
    leave_pair = total - by_pair
    leave_seed = []
    for s in np.unique(pairs):
        keep = (pairs != s).all(1)
        if keep.any():
            leave_seed.append(100*v[keep].mean())
    boot = 100*(bootstrap @ by_layout)/(k*(bootstrap @ counts))
    return dict(total=total, pp=100*total/v.size, pair_signs=sign_counts(by_pair),
                by_pair=by_pair.tolist(), omit_pair_counts=extent(leave_pair) if k>1 else None,
                omit_pair_pp=extent(100*leave_pair/((k-1)*n)) if k>1 else None,
                omit_layout_counts=extent(leave_row), omit_layout_pp=extent(100*leave_row/(k*(n-counts))),
                omit_seed_pp=extent(leave_seed),
                layout_percentiles_pp=np.percentile(boot,[2.5,97.5]).tolist())


def summarize():
    assert digest('PLAN.md') == (HERE/'PLAN.sha256').read_text().split()[0]
    assert digest('matches.json') == (HERE/'matches.sha256').read_text().split()[0]
    matched = json.loads((HERE/'matches.json').read_text())
    validation, test = panel('validation'), panel('test')
    row, goal = test['layout'], test['goal']
    counts = np.bincount(row)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    assert np.array_equal(row, np.repeat(np.arange(128),counts))
    result, fits, layouts, sample_rows, pair_layouts = {}, [], [], [], []
    for split,d in [('validation',validation),('test',test)]:
        ns = np.bincount(d['layout'])
        result[split] = dict(draws=int(d['attempts']),layouts=len(ns),goals=len(d['goal']),
                             min_goals=int(ns.min()),max_goals=int(ns.max()),moving_pairs=len(d['moving']))
    draws = np.random.default_rng(786423).integers(0,128,size=(10000,128))
    bootstrap = np.array([np.bincount(r,minlength=128) for r in draws],dtype=float)
    for a,name in enumerate(ARCH):
        first = START[a]
        val = (validation['position'][a,:,:,0,:,-1] == validation['goal']).sum(-1)
        nv = len(validation['goal'])
        expected = [[i+first,j+first] for i,j in match(val,nv)]
        assert matched[name]['pairs']==expected
        for arm, label in enumerate(ARMS):
            for j, rule in enumerate(RULES[1:],1):
                m = metric_rows(test['position'][a,:,arm],goal,j)
                for i in range(12):
                    seed = first+i
                    partners = [p[1-arm] for p in expected if p[arm] == seed]
                    fits.append(dict(architecture=name,arm=label,seed=seed,
                            matched_to=partners[0] if partners else '',rule=rule,
                            validation_hits=int(val[i,arm]),validation_goals=nv,
                            separation=float(test['separation'][a,i,arm].mean()),goals=len(goal),
                            **{k:int(v[i].sum()) for k,v in m.items()}))
        result[name] = {}
        for sample, seeds in [('matched',expected),('original',[[first+i]*2 for i in range(12)])]:
            if not seeds:
                result[name][sample] = None
                continue
            pairs = np.array(seeds)-first
            K = len(pairs)
            metrics = {}
            vh = np.stack([val[pairs[:,i],i] for i in range(2)],axis=1)
            fh = np.stack([(test['position'][a,pairs[:,i],i,0,:,-1]==goal).sum(-1)
                           for i in range(2)],axis=1)
            summary = dict(pairs=seeds,trials_per_arm=K*len(goal))
            for label, data, n in [('validation',vh,nv),('test',fh,len(goal))]:
                gap = data[:,1]-data[:,0]
                summary[label] = dict(hits=data.sum(0).tolist(),percent=(100*data.mean(0)/n).tolist(),
                    gap_pp=float(100*gap.mean()/n),mean_abs_gap_pp=float(100*abs(gap).mean()/n),
                    max_abs_gap_pp=float(100*abs(gap).max()/n),within_caliper=int((20*abs(gap)<=n).sum()),
                    perfect=(data==n).sum(0).tolist(),above95=(20*data>19*n).sum(0).tolist(),
                    below10=(10*data<n).sum(0).tolist())
            result[name][sample] = summary
            for j,rule in enumerate(RULES[1:],1):
                out = {}
                by_layout = {}
                paired = {}
                for i,arm in enumerate(ARMS):
                    paths = test['position'][a,pairs[:,i],i]
                    m = metrics[i] = metric_rows(paths,goal,j)
                    out[arm] = {k:int(v.sum()) for k,v in m.items()}
                    out[arm]['net_signs'] = sign_counts(m['net'].sum(1))
                    out[arm]['separation'] = float(test['separation'][a,pairs[:,i],i].mean())
                    out[arm]['fits_changed'] = int(m['change'].any(1).sum())
                    out[arm]['layouts_changed'] = int(len(np.unique(row[m['change'].any(0)])))
                    for k,v in m.items():
                        totals = np.add.reduceat(v,offsets,axis=1,dtype=np.int64)
                        by_layout[arm+'_'+k] = totals.sum(0)
                        paired[arm+'_'+k] = totals
                        if k in ('change','net'):
                            out[arm]['omit_fit_'+k] = extent(v.sum()-v.sum(1)) if K>1 else None
                            out[arm]['omit_layout_'+k] = extent(v.sum()-totals.sum(0))
                for l in range(128):
                    layouts.append(dict(architecture=name,sample=sample,rule=rule,layout=l,
                          goals=int(counts[l]),pairs=K,**{k:int(v[l]) for k,v in by_layout.items()}))
                for p,(left,right) in enumerate(seeds):
                    for l in range(128):
                        pair_layouts.append(dict(architecture=name,sample=sample,rule=rule,
                          base_seed=left,recover_seed=right,layout=l,goals=int(counts[l]),
                          **{k:int(v[p,l]) for k,v in paired.items()}))
                    sample_rows.append(dict(architecture=name,sample=sample,rule=rule,
                          base_seed=left,recover_seed=right,goals=len(goal),
                          base_validation_hits=vh[p,0],recover_validation_hits=vh[p,1],
                          **{arm+'_'+k:int(v[p].sum()) for i,arm in enumerate(ARMS) for k,v in metrics[i].items()}))
                both = metrics[0]['full'] & metrics[1]['full']
                neither = ~metrics[0]['full'] & ~metrics[1]['full']
                out['shared'] = dict(both_hit=int(both.sum()),both_miss=int(neither.sum()),
                          losses=[int((both & metrics[i]['loss']).sum()) for i in range(2)],
                          rescues=[int((neither & metrics[i]['rescue']).sum()) for i in range(2)])
                out['contrast'] = {k:contrasts(metrics[1][k].astype(int)-metrics[0][k],row,pairs,bootstrap)
                          for k in ('full','rescue','loss','change','net','filtered')}
                summary[rule] = out
    return result, fits, layouts, sample_rows, pair_layouts


def save_or_verify(name, value, generate):
    path = HERE/name
    if name.endswith('.csv'):
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(value[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(value)
        content = buf.getvalue()
    else:
        content = json.dumps(value,indent=2)+'\n'
    if generate:
        with path.open('x',newline='\n') as f:
            f.write(content)
    assert path.read_text()==content,name


if __name__ == '__main__':
    data = summarize()
    for name,d in zip(TABLES,data,strict=True):
        save_or_verify(name,d,'--generate' in sys.argv)
    for name in ARCH:
        for sample,d in data[0][name].items():
            if d is not None:
                print(name,sample,len(d['pairs']),'pairs')
                print(d['validation'],d['test'])
                print('Step change contrast',d['step']['contrast']['change'])
    print('All summaries verified.')
