import unittest
import numpy as np
import torch
from context12 import coord,b,s,conditional
from score12 import cross_boot,interval
from views12 import split,mode12,ORIGINAL
from norm12 import preserve
from scania import canonicalize


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        x=torch.rand(29,32,7)
        valid=torch.arange(32)[None,:]<torch.arange(4,33)[:,None]
        self.x,self.mask=canonicalize(x,valid)
        self.v=self.x[:,:,0,:]>=0

    def test_patch(self):
        z=self.x
        raw=z.clone()
        base,local=ORIGINAL(z,self.v,False)
        dense,unchanged=split(z,self.v,False,'global')
        torch.testing.assert_close(raw,z)
        torch.testing.assert_close(local,unchanged,rtol=0,atol=0)
        torch.testing.assert_close(dense.sum(-1),base.sum(-1))
        self.assertFalse(dense.masked_select(~self.v[:,:,None,:]).any())
        for j in range(3):
            m=self.v[:,:,j]&self.v[:,:,j+1]
            torch.testing.assert_close((dense[...,j]-dense[...,j+1])[m],.5*(base[...,j]-base[...,j+1])[m])

    def test_no_leak(self):
        z=self.x.clone()
        a,l=split(z,self.v,False,'global')
        z[:,-1]+=1.
        c,r=split(z,self.v,False,'global')
        torch.testing.assert_close(a[:,:-1],c[:,:-1])
        torch.testing.assert_close(l[:,:-1],r[:,:-1])
        self.assertGreater((r[:,-1]-l[:,-1]).abs().sum(),0)

    def test_rollback(self):
        with self.assertRaises(ValueError):
            with mode12('global'):
                coord.views(self.x,self.v,True)
        self.assertIs(coord.views,ORIGINAL)

    def test_gradients(self):
        z=self.x.detach().clone().requires_grad_(True)
        a,l=split(z,self.v,False,'global')
        (a.sum()+l.sum()).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(z.grad.masked_select(~self.v[:,:,None,:]).any())

    def test_norm(self):
        g=torch.tensor([[3.,4.],[1.,1.],[0.,0.],[4.,-4.]])
        l=torch.tensor([[-1.,2.],[-1.,-1.],[0.,0.],[-1.,1.]])
        x,y=preserve(g,l,.4,1.6)
        torch.testing.assert_close((g+l).norm(dim=-1),(x+y).norm(dim=-1))
        for j in [1,2,3]:
            torch.testing.assert_close(x[j],g[j])
            torch.testing.assert_close(y[j],l[j])

    def test_pairing(self):
        n=np.repeat([12,13,25],3)
        t=np.tile([1.,2.,121.],3)
        d=dict(n=n,u=t,event=np.ones(9,bool),bands=dict(short=n<=12,middle=n==13,long=n>24))
        risk=-t.copy()
        risk[3]=risk[4]
        counts,points=conditional(d,risk)
        np.testing.assert_array_equal(counts,np.full(9,3))
        self.assertAlmostEqual(points[4],2.5/3)
        w=np.stack([np.ones(9),np.arange(1,10)]).astype('f')
        draws=dict(cross_boot(d,risk,w))
        self.assertAlmostEqual(draws['middle'][0],points[4])
        self.assertAlmostEqual(draws['middle'][1],(4*5*.5+4*6+5*6)/(4*5+4*6+5*6))
        self.assertAlmostEqual(np.average(points,weights=counts),s.a.simple(risk,t,d['event']))

    def test_resampling(self):
        values=np.array([[.1,.2,.3],[.4,.3,.2]])
        stats,x=interval(np.array([.2,.3]),values,np.full((3,2),.5))
        self.assertAlmostEqual(stats['joint_low'],stats['low'])
        np.testing.assert_allclose(x,.25)


if __name__=='__main__':
    unittest.main()
