"""Validate saved data for the two controls using direct distances and an alternative basis.
Read-only. No model generation or optimizer calls. This copy checks valid/007 only.
"""
from pathlib import Path
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
import numpy as np,csv,sys
from numpy.linalg import norm
root=Path(__file__).resolve().parent
def null(D):
    _,s,L=np.linalg.svd(D,full_matrices=len(D)<D.shape[1])
    return L[sum(s>1e-8):].T

def floor_basis(mask):
    indices=np.flatnonzero(mask==0)
    return np.kron(np.eye(2),np.linalg.qr(np.eye(100)[:,indices[:-1]]-np.eye(100)[:,indices[-1:]])[0])

def bound(data,prefix,idx,n,ex,b,H,L,target,ix=None):
    v,s,A=[data[prefix+a][idx:idx+n] for a in ['v','s','A']]
    lam=data[prefix+'lam'][ex[0]]
    if ix is not None:
        # The weighted average of all correct-minus-rival margins bounds their minimum above.
        mix=-v.copy()
        mix[np.arange(n),ix]=0
        assert mix.min()>=0 and abs(mix.sum()-1)<1.e-10 and norm(v.sum(1))<1.e-10
    if not H.shape[1]:
        return (v*(np.maximum(b,0)@L.T-target)).sum()
    assert s.min()>0 and A.min()>=0 and A.max()<=1 and lam>0
    a=v@L
    quad=np.maximum(a,0)/(4*s)
    lin=np.minimum(a,0)*A+2*(s+b)*quad
    const=(((s+b)**2)*quad+np.minimum(a,0)*A*b).sum()-(v*target).sum()
    r=lin@H;r-=r.mean(0)
    M=lam*np.eye(H.shape[1])-np.stack([H.T@(u[:,None]*H) for u in quad])
    a=np.linalg.solve(np.linalg.cholesky(M),r[:,:,None])
    return const+lam*ex[1]+.25*(a*a).sum()
def run(new):
    p=root if new else root.parent/'solutions'
    d=dict(np.load((root if new else root.parent/'replica')/'inputs.npz'))
    stat=np.zeros(5)
    tolerance=1.e-7
    for part in range(8 if new else 6):
        stem=('shard' if new else 'label')+str(part)
        cs=dict(np.load(p/(stem+'.npz')))
        rs=list(csv.DictReader((p/(stem+'.csv')).open()))
        if not new:
            ms=dict(np.load(p/f'alone{part}.npz'))
            ar=list(csv.DictReader((p/f'alone{part}.csv').open()))
        q=0
        for a,row in enumerate(rs):
            i=int(np.flatnonzero(d['source']==int(row['source']))[0]);j=int(row['seed'])-1001
            X=d['x'][i].astype(float)
            x=X[1:].reshape(-1)
            if a%12==0:
                F=floor_basis(X[0])
                g=d['goals'][slice(*d['offsets'][i:i+2])].astype(float)
                D=F@null((g-g.mean(0))@F)
                ix=np.flatnonzero((x==d['truth'][i]).all(1))
            t=d['p'][j,i,ix].astype(float);n=len(t)
            p0=t.mean(0);E=norm(t-p0)**2
            W,b,L,out=[d['read.'+k][j].astype(float) for k in ('0.weight','0.bias','2.weight','2.bias')]
            W=W@np.eye(200)[d['crop'][i]]
            h=(p0-x)@W.T+b
            Y=lambda t:np.maximum((t-x)@W.T+b,0)@L.T
            label=lambda t:Y(t)+out
            def margin(y):
                m=label(y)
                best=m[np.arange(n),ix].copy()
                m[np.arange(n),ix]=-np.inf
                return float((best-m.max(1)).min())
            def test(y,is_floor=True,tie=False,values=False):
                z=y-p0
                e=max(norm(z.mean(0)),abs(norm(z)**2-E))
                if is_floor:
                    v=z.reshape(n,2,100)
                    e=max(e,np.max(abs(v.sum(2))),np.max(abs(v[:,:,X[0]>0])))
                if tie:
                    e=max(e,np.max(abs(((y[:,None]-g)**2).sum(2)-((t[:,None]-g)**2).sum(2).mean(0))))
                if values:e=max(e,norm(Y(y)-Y(t)))
                assert e<tolerance,e
                stat[0]=max(stat[0],e)
            B=F@null((g-p0)@F) if n==2 else D
            ub=bound(cs,'',q,n,(a,E),h,W@B,L,-out,ix)
            du=bound(cs if new else ms,'d' if new else '',q,n,(a,E),h,W@(D if new else F),L,Y(t))
            delta=max(0,-du/max(norm((cs['dv'] if new else ms['v'])[q:q+n]),1e-12))
            dis=abs(ub-float(row['joint_upper' if new else 'upper']))
            old=float(row['floor_delta'] if new else ar[a]['head_drift'])
            stat[1]=max(stat[1],dis)
            stat[2]=max(stat[2],abs(delta-old))
            assert dis<tolerance and abs(delta-old)<tolerance,(i,j,ub,delta,old)
            score=cs['ties' if new else 'both'][a,:n]
            head=cs['labels' if new else 'head'][a,:n]
            if norm(score)>0:
                test(score,tie=True)
                m=margin(score)
                assert abs(m-float(row['tied_margin' if new else 'procrustes']))<tolerance and m<ub+tolerance
            else:assert float(row['tied_margin' if new else 'procrustes'])==-999
            test(head)
            h0=margin(head)
            actual=cs['head'][a,:n] if new else ms['head'][a,:n]
            if norm(actual)>0:
                test(actual,values=True)
                h0=max(h0,margin(actual))
            assert abs(h0-float(row['head_only']))<tolerance
            if new:
                r=cs['unrestricted'][a,:n]
                if int(row['raw_joint']):test(r,False,True,True)
                else:assert norm(r)==0
                assert int(row['label_conflict'])==int(norm(score)>0 and h0>.001 and ub<-.001 and norm(r)>0 and margin(t)>.001)
                assert int(row['relax'])==int(norm(r)>0 and margin(t)>.001 and delta>.001 and norm(score)>0 and margin(score)>.001)
            q+=n
            stat[3]+=1;stat[4]+=n
        assert q==len(cs['v'])
    print('fresh' if new else 'development','max witness, upper bound, drift variation, menus, commands',stat,flush=True)
if __name__=='__main__':run(True)
