"""Brute-force comparisons with subset enumeration and two-step success paths."""
import unittest,itertools
import numpy as np
from physical import mean_costs,regret,backup,force
class Test(unittest.TestCase):
    def test_worst(self):
        rng=np.random.default_rng(763)
        z=np.array([0,2,0,2,1,2,1])
        groups=[np.where(z==k)[0] for k in range(3)]
        def subsets(h):
            return [np.array(q) for n in range(1,len(h)+1) for q in itertools.combinations(h,n)]
        for _ in range(80):
            c=rng.normal(size=len(z))
            H=mean_costs(c,z)
            low,high=[np.array([f(c[x]) for x in groups]) for f in (min,max)]
            pred=set(np.where(low<=high.min())[0])
            true=set();rem=set()
            for sub in itertools.product(*map(subsets,groups)):
                true.add(np.argmin([min(c[q]) for q in sub]))
                rem.add(np.argmin([np.mean(c[q]) for q in sub]))
            self.assertEqual(pred,true);self.assertEqual(rem,true)
            self.assertIn(H.argmin(),true)
            for i in range(3):
                u=force(c,z,i,1.e-6)
                self.assertTrue(np.max(u[z==i])<np.min(u[z!=i]))
                self.assertAlmostEqual(np.max(abs(mean_costs(u,z)-H)),regret(H)[i]+1.e-6)
    def test_two_steps(self):
        rng=np.random.default_rng(9)
        for _ in range(500):
            c=rng.normal(size=4);d=rng.normal(size=(4,6));hit=rng.random((4,6))<.45
            hit[0,0]=True
            child,_=backup(d,np.where(hit,0,np.inf))
            eps,i=backup(c,child)
            ref=min(max((c[r]-min(c))*.5,(d[r,k]-min(d[r]))*.5) for r,k in zip(*np.where(hit)))
            self.assertAlmostEqual(eps,ref);self.assertTrue(child[i]<=eps)
    def test_edges(self):
        self.assertTrue(np.isinf(backup([1,2],[np.inf,np.inf])[0]))
        for z in [[0,2],[0,1,2],[0.,1.]]:
            with self.assertRaises(ValueError):mean_costs([5,2],z)
        with self.assertRaises(ValueError):backup([1,2],[0,-1])
        with self.assertRaises(ValueError):force([1,2],[0,1],1,0.)
if __name__=='__main__':unittest.main()

