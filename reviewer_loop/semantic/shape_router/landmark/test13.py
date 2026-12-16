"""Tests on synthetic records only."""
import unittest
import numpy as np
import torch
from follow13 import select
from diagnose13 import effect
from experts13 import losses,matching
from data13 import ROOT,history,ShapeTeacher
from reviewer_loop.semantic.shape_router.test_history import sample
from scania_revision.horizon_loss import horizon_loss


class Checks(unittest.TestCase):
    def test_permutation(self):
        import itertools
        loss=np.arange(12).reshape(4,3)**2
        route=np.array([2,1,2,0])
        teacher=np.array([0,0,1,1])
        w=np.array([[2,0,1,1],[1,3,0,0]],float)
        gains=matching(loss,route,teacher,w)
        for i,weights in enumerate([np.ones(4),*w]):
            ix=np.repeat(np.arange(4),weights.astype(int))
            for j,strata in enumerate([teacher*0,teacher]):
                null=[loss[ix,route[list(p)]].mean() for p in itertools.permutations(ix)
                      if np.array_equal(strata[ix],strata[list(p)])]
                self.assertAlmostEqual(gains[j,i],np.mean(null)-loss[ix,route[ix]].mean())

    def test_strict_window(self):
        t=np.array([5,6,7,36,66,96,156,216,276,306])
        early,grid=select(t,6,306)
        np.testing.assert_array_equal(t[early],[7,36,66,96,156])
        np.testing.assert_array_equal(t[grid],[36,96,156,216,276])
        _,grid=select(t,6,276)
        self.assertTrue((grid==-1).all())

    def test_incomplete(self):
        early,grid=select(np.arange(8),2,7)
        self.assertTrue((early==-1).all() and (grid==-1).all())
        with self.assertRaises(ValueError):
            select(np.array([1,2,2]),1,8)

    def test_schedule_specific_prefix(self):
        raw=sample()
        ids=np.arange(40)[::-1]
        a=6+ids%13
        before=history(raw,ids,a)
        teacher=ShapeTeacher().fit(before)
        m=raw.time_step>raw.vehicle_id.map(dict(zip(ids,a)))
        raw.loc[m,raw.columns.difference(['time_step','vehicle_id'])]=np.nan
        after=history(raw,ids,a)
        for mode in ['parts','score']:
            x,y=teacher.transform(before,mode)
            u,v=teacher.transform(after,mode)
            np.testing.assert_array_equal(x,u)
            np.testing.assert_array_equal(y,v)

    def test_likelihood(self):
        rng=np.random.default_rng(123)
        z=rng.normal(size=(8,3,10))
        u=np.array([11.,12.,13.,24.,119.,120.,121.,150.])
        event=np.array([False,True,True,False,True,True,True,False])
        actual=losses(z,u,event)
        for j in range(3):
            out=horizon_loss(torch.tensor(z[:,j]),torch.tensor(u),torch.tensor(event),
                             torch.arange(12.,121.,12.))
            self.assertAlmostEqual(actual[:,j].mean(),out.nll.item())

    def test_adjusted(self):
        rng=np.random.default_rng(21)
        route=rng.integers(0,3,300)
        cov=rng.normal(size=(300,6))
        y=rng.uniform(size=(300,7))
        y[:,0]=.7*(route==1)+.04*cov[:,2]+.1
        y[:,2]=.1*(route==1)+.4
        beta,psi,ok=effect(route,y,cov)
        np.testing.assert_allclose(beta,[.7,.1])
        self.assertTrue(ok.all())
        self.assertFalse(psi[route==0].any())


if __name__=='__main__':
    unittest.main()
