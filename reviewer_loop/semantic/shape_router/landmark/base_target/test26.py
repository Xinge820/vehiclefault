import unittest
import torch
import numpy as np
from train26 import penalty
from within26 import within,residual
from influence26 import delete_one


class Checks(unittest.TestCase):
    def test_shared_and_routed(self):
        h=torch.tensor([2.,1.,5.,-1.],requires_grad=True)
        update=torch.tensor([1.,1.,-1.,2.],requires_grad=True)
        y=torch.tensor([1.,2.,1.,2.])
        aux=penalty(h[:,None],y)
        gh,gb=torch.autograd.grad(aux,(h,update),allow_unused=True)
        self.assertIsNone(gb)
        self.assertGreater(gh.norm().item(),0)
        dz=torch.autograd.grad(penalty((h+update)[:,None],y),update)[0]
        self.assertGreater(dz.norm().item(),0)
        torch.testing.assert_close(aux,penalty((3*h+7)[:,None],y))
        self.assertTrue(torch.isfinite(penalty(h[:,None],torch.ones_like(h))))

    def test_count_offsets(self):
        n=torch.tensor([12.,13.,12.,13.,25.])
        x=torch.tensor([1.,2.,3.,7.,9.],requires_grad=True)
        y=torch.tensor([-2.,3.,8.,4.,1.])
        torch.testing.assert_close(residual(x,n),torch.tensor([-1.,-2.5,1.,2.5,0.]))
        fn=lambda a,b:within(a[:,None],torch.stack([b,n],1))
        torch.testing.assert_close(fn(x,y),fn(x+2*n,y-n))
        grad=torch.autograd.grad(fn(x,y),x)[0]
        for size in n.unique():
            self.assertAlmostEqual(grad[n==size].sum().item(),0.,places=6)

    def test_remove_both_roles(self):
        # A vehicle with a later repair can also be a comparator for an earlier one.
        ids=np.arange(5)
        early=np.array([1,2,3])
        pairs=early[:,None]<ids[None,:]
        credit=np.array([[0,0,.5,1,-1],[0,0,0,-1,1],[0,0,0,0,1]])
        point,diff=delete_one(ids,early,pairs,credit)
        for k in ids:
            m=(early!=k)[:,None] & (ids!=k)[None,:]
            self.assertAlmostEqual(point+diff[k],credit[m].sum()/pairs[m].sum())


if __name__=='__main__':unittest.main()
