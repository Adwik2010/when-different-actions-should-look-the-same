"""Compare against a separate LP in costs as well as explicit rank examples."""
import unittest
import numpy as np
from scipy.optimize import linprog
from ordinal import attainable,witness
class Test(unittest.TestCase):
    def test_example(self):
        self.assertEqual(attainable([0,1,2,3],[0,1,0,1]),[0])
        self.assertEqual(attainable([0,1,2,3],[0,1,1,0]),[0,1])
        self.assertEqual(attainable([0],[0]),[0])
    def test_invalid(self):
        for p,z in [([1,1],[1,0]),([1,0],[2,0]),([0,1],[0]),([0.5,1],[1,0])]:
            with self.assertRaises(ValueError):witness(p,z,0)
    def test_cost_form(self):
        rng=np.random.default_rng(981)
        for _ in range(70):
            n=rng.integers(4,11)
            z=np.unique(rng.integers(0,4,size=n),return_inverse=True)[1]
            p=rng.permutation(n)
            a=np.eye(1+max(z))[z].T
            a/=a.sum(1,keepdims=True)
            for k in range(len(a)):
                C=np.vstack([np.diff(np.eye(n)[p],axis=0),np.delete(a,k,0)-a[k]])
                test=linprog(np.ones(n),A_ub=-C,b_ub=-np.ones(len(C)),bounds=(0,None),method='highs')
                w=witness(p,z,k)
                self.assertEqual(test.success,w is not None)
                if w is not None:
                    self.assertTrue((C@w>.99).all())
if __name__=='__main__':unittest.main()
