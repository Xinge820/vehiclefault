import unittest
from predict21 import torch,np,half,boost,hook,shuffle


class FusionTests(unittest.TestCase):
    def test_center(self):
        x=torch.randn(5,8,1280,dtype=torch.double,requires_grad=True)
        mu=x.detach()[:,:,256:].mean((0,1))
        out=boost(x,mu,8.)
        torch.testing.assert_close(out[:,:,:256],x[:,:,:256])
        torch.testing.assert_close(out[:,:,256:].mean((0,1)),mu)
        out.sum().backward()
        torch.testing.assert_close(x.grad[:,:,256:],torch.full_like(out[:,:,256:],8.))
        torch.testing.assert_close(x.grad[:,:,:256],torch.ones_like(out[:,:,:256]))

    def test_no_extra_parameters(self):
        p=torch.nn.Linear(1280,256)
        x=torch.randn(3,8,1280)
        h=p.register_forward_pre_hook(hook(torch.zeros(1024),1.))
        y=p(x)
        h.remove()
        torch.testing.assert_close(y,p(x))
        h=p.register_forward_pre_hook(half)
        z=p(x)
        h.remove()
        torch.testing.assert_close(z,p(torch.cat([x[:,:,:256]/2,x[:,:,256:]],-1)))

    def test_permutation(self):
        n=np.tile([12,13,25,5,24,32],3)
        r=np.repeat(np.arange(3),6)
        idx=shuffle(r,n,42)
        np.testing.assert_array_equal(r[idx],r)
        np.testing.assert_array_equal(np.sort(idx),np.arange(len(n)))
        self.assertFalse((idx==np.arange(len(n))).any())


if __name__=='__main__':unittest.main()
