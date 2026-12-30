import unittest,itertools
import numpy as np
from decision_audit import audit,from_traces
class Test(unittest.TestCase):
    def test_opening(self):
        n=dict(scores=[1,7,3],groups=from_traces(['hold','hold','right']),children=[False,True])
        r=audit(n,ordinal=True)
        self.assertFalse(r['full'])
        self.assertTrue(r['pooled'] and r['flip'])
        self.assertEqual(r['removals_to_flip'],1)
        self.assertEqual(r['hit_path'],[(1,[0])])
        self.assertEqual(r['mean_shift_to_hit'],0)
    def test_interleaving(self):
        n=dict(scores=[1,2,3,4],groups=[0,1,0,1],children=[False,True])
        r=audit(n,ordinal=True)
        self.assertEqual(r['mean_shift_to_hit'],.5)
        self.assertFalse(r['ordinal_can_guarantee_hit'])
        self.assertTrue(r['best'])
    def test_against_enumeration(self):
        rng=np.random.default_rng(4481)
        def make(d):
            if d==0:return bool(rng.integers(2))
            return dict(scores=rng.integers(0,6,size=4).tolist(),groups=rng.permutation([0,1,2,0]).tolist(),
                        children=[make(d-1) for i in range(3)])
        def best(n):
            if isinstance(n,bool):return {n:0,not n:np.inf}
            out={True:np.inf,False:np.inf}
            below=[best(v) for v in n['children']]
            for retain in itertools.product([0,1],repeat=4):
                kept=[(s,g,i) for i,(s,g) in enumerate(zip(n['scores'],n['groups'])) if retain[i]]
                if len(set(g for s,g,i in kept))!=3:continue
                b=below[min(kept)[1]]
                for y in out:out[y]=min(out[y],4-sum(retain)+b[y])
            return out
        for t in range(50):
            n=make(3);r=audit(n);b=best(n)
            for y,title in [(True,'hit'),(False,'miss')]:
                self.assertEqual(b[y],r['deletions_to_'+title])
                path=r[title+'_path']
                if np.isfinite(b[y]):
                    q=n
                    for target,deleted in path:
                        g=min((s,j,i) for i,(s,j) in enumerate(zip(q['scores'],q['groups'])) if i not in deleted)[1]
                        self.assertEqual(g,target)
                        q=q['children'][g]
                    self.assertEqual(q,y)
    def test_fixed_filter(self):
        n=dict(scores=[1,7,3],groups=[0,0,1],children=[False,True])
        self.assertFalse(audit(n)['fixed'])
        n['keep']=[False,True,True]
        self.assertTrue(audit(n)['fixed'])
        top=dict(scores=[1,0,1],groups=[1,0,0],children=[n,False],keep=[True,False,True])
        self.assertTrue(audit(top)['fixed'])
        self.assertFalse(audit(top)['full'])

    def test_invalid_filter(self):
        for bad in ([0,1,1],[True,False],[False,False,True],[True,True,False]):
            with self.assertRaises(ValueError):
                audit(dict(scores=[1,7,3],groups=[0,0,1],children=[False,True],keep=bad))

    def test_ties(self):
        n=dict(scores=[0,0],groups=[1,0],children=[True,False])
        self.assertTrue(audit(n)['worst'])
        with self.assertRaises(ValueError):audit(n,ordinal=True)
        n['children']=[]
        with self.assertRaises(ValueError):audit(n)
if __name__=='__main__':unittest.main()
