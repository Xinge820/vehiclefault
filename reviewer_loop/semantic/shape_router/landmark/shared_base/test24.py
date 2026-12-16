import unittest
from types import SimpleNamespace
from train24 import torch,np,objective,base_logits
from common24 import components


class TestBase(unittest.TestCase):
    def test_paths(self):
        torch.manual_seed(24)
        net=SimpleNamespace(head_hazard=torch.nn.Linear(6,3))
        x=torch.randn(8,6,requires_grad=True)
        d=torch.randn_like(x,requires_grad=True)
        w=torch.ones(2,4)/4
        zero=torch.zeros(3)
        base=base_logits(net,x,w,zero)
        full=base_logits(net,x+d,w,zero)
        expected=net.head_hazard(x.reshape(2,4,6).mean(1))
        torch.testing.assert_close(base,expected)
        torch.testing.assert_close(full-base,torch.nn.functional.linear(d.reshape(2,4,6).mean(1),net.head_hazard.weight))
        route=torch.tensor(1.,requires_grad=True)
        objective(full.sum(),base.sum(),route).backward()
        torch.testing.assert_close(d.grad,.8*x.grad)
        self.assertEqual(route.grad.item(),1.)

    def test_common(self):
        base=np.zeros((3,10))
        z=np.ones((3,3,10))
        self.assertEqual(components(z,base)['fraction'],1)
        z[:,0]=0
        z[:,1]=-1
        self.assertEqual(components(z,base)['fraction'],0)


if __name__=='__main__':unittest.main()
