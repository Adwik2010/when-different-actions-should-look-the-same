"""Recompute main-text counts and intervals from the earlier frozen experiments."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'audit'))
from ordinal import witness

def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def total(rows,*cols):
    return np.array([sum(int(r[k]) for r in rows) for k in cols])

def interval(x,tests):
    x=np.asarray(x)
    half=t.ppf(1-.025/tests,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.round([x.mean(),x.mean()-half,x.mean()+half],5)

def box():
    for panel,n in [('fresh',3072),('winners',1536)]:
        rows=[r for i in range(8) for r in read(f'boxoban/{panel}/shard{i}.csv')]
        controlled=[r for r in rows if int(r['separate'])]
        excluded=sum(int(r['label_conflict']) for r in controlled)
        compatible=sum(float(r['tied_margin'])>.001 for r in controlled)
        assert len(rows)==n
        print(panel,'all, controlled, excluded, compatible, open:', n,len(controlled),excluded,compatible,len(controlled)-excluded-compatible)
        assert [len(controlled),excluded,compatible]==([2260,208,1077] if panel=='fresh' else [1130,131,513])
    selected=[r for r in read('boxoban/first_choices.csv') if int(r['seed'])>=1001]
    x=total(selected,'goals','changes','raw','pooled','drop')
    print('Replication goals, disagreements, viable first choices (raw, pooled, no holds)',x)
    assert x.tolist()==[48380,4662,24421,27608,36248]

def navigation():
    rows=read('navigation/results.csv')
    for panel,n in [('old',17664),('new',26256)]:
        rr=[r for r in rows if r['panel']==panel]
        assert total(rr,'n')[0]==n
        for arm in ('raw','rank','tied'):
            s,f,b,fl=total(rr,*[arm+'_'+k for k in ('safe','full','best','flip')])
            assert b-s==fl
            print(panel,arm,'stable hit, possible loss, possible rescue, stable miss:',s,f-s,b-f,n-b)
        f,g,l=total(rr,'rank_full','tied_gain','tied_loss')
        print('From calibration to penalty, actual:',f-l,l,g,n-f-g)
        assert f+g-l==total(rr,'tied_full')[0]
        for field in ('root','fit'):
            gr=[[r for r in rr if r[field]==k] for k in sorted({r[field] for r in rr})]
            for a,b in [('tied_full','rank_full'),('tied_safe','rank_pool')]:
                x=np.array([np.subtract(*total(rs,a,b)) for rs in gr])
                loo=x.sum()-x
                print(a,field,'positive, net, omission range',sum(x>0),x.sum(),min(loo),max(loo))
        if panel=='old':
            for comparator in ['rank','raw']:
                for suffix in ['full','flip']:
                    x=[100*np.subtract(*total(rs,'tied_'+suffix,comparator+'_'+suffix))/total(rs,'n')[0] for rs in gr]
                    print('Penalty minus',comparator,suffix,interval(x,4))
    im=read('navigation/imitation.csv')
    for scope in ('all','conflict'):
        for arm in ('raw','distill','broad'):
            rs=[r for r in im if r['depth']=='2' and r['scope']==scope and r['arm']==arm]
            print(scope,arm,'trials, hits, guaranteed pooled agreement:',total(rs,'n','hits','mean_first_all'))

def ranks():
    d=np.load(root/'navigation/ordinal.npz')
    assert len(d['keys'])==185
    counts={}
    offset=0
    for tnum,((panel,start,fit,goal),m) in enumerate(zip(d['keys'].astype(int),d['sizes'].astype(int))):
        order=d['orders'][offset:offset+m].astype(int)
        classes=d['groups'][offset:offset+m].astype(int)
        hit=d['hits'][offset-tnum:offset-tnum+m-1]
        first=classes[0,order[0,0]]
        assert not hit[first,order[1+first,0]]
        def possible(node,j):
            return witness(order[node],classes[node],int(j)) is not None
        good=any(possible(0,i) and any(possible(i+1,j) for j in np.unique(classes[i+1,hit[i].astype(bool)]))
                 for i in range(m-1) if hit[i].any())
        counts.setdefault((panel,start),[]).append(int(good))
        offset+=m
    assert offset==len(d['orders'])
    for panel,code in enumerate(('old','new')):
        by_start=[]
        rows=[r for r in read('navigation/results.csv') if r['panel']==code]
        for k in range(16+8*panel):
            f,b,w=total([r for r in rows if int(r['root'])==k],'rank_full','rank_best','tied_safe')
            vals=counts.get((panel,k),[])
            assert len(vals)==b-f
            by_start.append(w-f-sum(vals))
        x=np.array(by_start)
        print('Ordinal comparison, net and minimum without one start',x.sum(),x.sum()-x.max())
        assert (x.sum(),x.sum()-x.max())==[(140,-14),(35,-112)][panel]

def dash():
    rows=read('dash/transfer.csv')
    for m in ('calibration','penalty'):
        n,h,w,p=total([r for r in rows if r['method']==m],'goals','full','worst','pooled')
        print(m,'n, misses, worst hits, pooled hits',n,n-h,w,p)
    rows=read('dash/metrics.csv')
    def col(a,k):
        return np.array([float(r[k]) for r in sorted(rows,key=lambda r:int(r['seed'])) if r['arm']==a])
    for a,b in [('recover','base'),('recover','posterior'),('shuffle','posterior')]:
        print(a,b,'separation and change contrasts',interval(col(a,'separation')-col(b,'separation'),6),
              interval(100*(col(a,'flips')-col(b,'flips'))/1758,6))
    for family in ['cnn','film']:
        d=np.load(root/'dash'/(family+'.npz'))
        y=d['position'][...,-1]==d['goal']
        for a,arm in enumerate(d['arms']):
            for j in (1,2):
                delta=y[:,a,j].astype(int)-y[:,a,0]
                path=(d['position'][:,a,j]!=d['position'][:,a,0]).any(-1)
                dr=delta.sum()-delta.sum(1)
                dl=delta.sum()-np.bincount(d['layout'],weights=delta.sum(0))
                print(family,arm,d['rules'][j],'full hits, rescues, losses, paths, fits changed, net, omit fit / layout',
                      y[:,a,0].sum(),(delta>0).sum(),(delta<0).sum(),path.sum(),delta.any(1).sum(),delta.sum(),
                      (dr.min(),dr.max()),(int(dl.min()),int(dl.max())))
        if family=='film':
            change=(y[:,:,1]!=y[:,:,0]).sum(-1)
            smaller=d['separation'].mean(2)[:,1]<d['separation'].mean(2)[:,0]
            assert ((change[:,1]>change[:,0]) & smaller).sum()==7

if __name__=='__main__':
    box()
    navigation()
    ranks()
    dash()
