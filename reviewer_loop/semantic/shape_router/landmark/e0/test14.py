"""Synthetic tests do not require raw vehicle records or models."""
import unittest
from unittest.mock import patch
import numpy as np
from fit14 import targets,factor,project,step
from target14 import fold_ids
from exchange14 import exchange
from final14 import final


class ExpertTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(114)

    def test_identity(self):
        x=self.rng.normal(size=(45,256))
        w=self.rng.normal(size=(256,10))
        update=self.rng.normal(size=(3,256,10))*.01
        b,a=factor(update,w)
        self.assertEqual(b.shape,(3,256,16))
        self.assertEqual(a.shape,(3,16,256))
        for j in range(3):
            np.testing.assert_allclose((x+8*x@b[j]@a[j])@w,x@(w+update[j]),atol=1e-6)

    def test_vehicle_folds(self):
        ids=self.rng.integers(0,70,500)
        ix=fold_ids(ids)
        self.assertEqual(set(ix),set(range(5)))
        for i in np.unique(ids):self.assertEqual(len(set(ix[ids==i])),1)
        np.testing.assert_array_equal(ix,fold_ids(ids[::-1])[::-1])

    def test_orthogonal(self):
        x=self.rng.normal(size=(1000,25))
        score=x[:,2]+x[:,4]
        y=x@project(x,score)
        np.testing.assert_allclose(y.mean(0),0,atol=1e-10)
        np.testing.assert_allclose(y.T@score,0,atol=1e-9)

    def test_censor(self):
        hit,known=targets(np.array([4,12,12,121,120,13]),np.array([0,0,1,1,1,1],bool))
        np.testing.assert_array_equal(hit.sum(1),[0,0,1,0,1,1])
        np.testing.assert_array_equal(known.sum(1),[0,1,1,10,10,2])

    def test_exchange(self):
        r=np.arange(30)%3
        x=self.rng.uniform(size=(30,1))+np.array([0.,.2,.1])
        w=self.rng.integers(1,4,size=(9,len(x))).astype(float)
        _,t=exchange(x,r,w)
        np.testing.assert_allclose(t['swap_avg'],0.,atol=1e-12)
        np.testing.assert_allclose(t['matching'],0.,atol=1e-12)
        _,t=exchange(x-.1*np.eye(3)[r],r,w)
        np.testing.assert_allclose(t['swap_avg'],.1)

    def test_final_without_validation(self):
        x=self.rng.normal(size=(500,28))
        x[:,0]=1
        tr=dict(x=x,w=self.rng.normal(size=(28,10))*.02,orig=self.rng.normal(size=(3,28,10))*.001,
                bias=np.full(10,-4.),u=self.rng.uniform(1,160,len(x)),e=self.rng.uniform(size=len(x))<.1,
                r=np.arange(len(x))%3)
        target=self.rng.normal(size=(len(x),1))*.2-4
        with patch('transfer14.auxiliary',return_value=target):
            out=final(tr)
        np.testing.assert_allclose(out['Tied'][1],out['Tied'][0])
        self.assertGreater(np.linalg.norm(out['Balanced'][0]-out['Balanced'][1]),0.)
        self.assertTrue(np.isfinite(out['Balanced']).all())


if __name__=='__main__':unittest.main()
