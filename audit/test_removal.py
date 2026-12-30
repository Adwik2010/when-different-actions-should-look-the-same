import unittest, itertools
import numpy as np
from removal import deletions,min_to_terminal,witness

def enumerate_costs(s,z):
    best=np.full(max(z)+1,np.inf)
    for keep in itertools.product((False,True),repeat=len(s)):
        if len(set(z[list(keep)]))!=len(best):continue
        t=min((s[k],z[k],k) for k in np.flatnonzero(keep))
        best[t[1]]=min(best[t[1]],len(s)-sum(keep))
    return best

class Test(unittest.TestCase):
    def test_all_subsets(self):
        rng=np.random.default_rng(83003)
        for z in ([0],[1,0],[0,1,1,2,2],[2,0,1,0,2,1,3],[2,1,0,2,0,1,1,2]):
            z=np.array(z)
            rows=rng.integers(0,4,(60,len(z)))
            x=deletions(rows,z)
            for s,r in zip(rows,x):
                np.testing.assert_equal(r,enumerate_costs(s,z))
                for g,n in enumerate(r):
                    mask=witness(s,z,g)
                    if np.isfinite(n):
                        self.assertEqual(n,len(mask))
                        self.assertEqual(g,min((c,z[j],j) for j,c in enumerate(s) if j not in mask)[1])
                    else:self.assertIsNone(mask)
    def test_tree(self):
        rng=np.random.default_rng(521)
        for _ in range(100):
            s=rng.normal(size=(4,5));z=np.array([0,2,0,1,1])
            r=deletions(s,z)
            terminal=rng.integers(2,size=(3,3))
            child,_=min_to_terminal(r[1:],np.where(terminal,0,np.inf))
            out,_=min_to_terminal(r[0],child)
            e=np.array([enumerate_costs(a,z) for a in s])
            self.assertEqual(out,min([e[0,j]+e[1+j,k] for j,k in zip(*np.where(terminal))]+[np.inf]))
    def test_invalid(self):
        for a in (-1,1.5,np.nan):
            with self.assertRaises(ValueError):min_to_terminal([a],[1])
        with self.assertRaises(ValueError):min_to_terminal([1],[0,1])
        with self.assertRaises(ValueError):witness([0,1],[0,1],-1)
if __name__=='__main__':unittest.main()
