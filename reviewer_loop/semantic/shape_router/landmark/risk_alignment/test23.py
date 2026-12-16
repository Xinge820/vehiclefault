import unittest
import torch
import torch.nn.functional as F
from loss23 import matched_rank


class TestRanking(unittest.TestCase):
    def check_rank(self,t,e,r,n,mu):
        return matched_rank(mu,torch.tensor(t),torch.tensor(e,dtype=torch.bool),
                            torch.tensor(r)[:,None],torch.tensor(n))

    def test_censor_ties_and_boundaries(self):
        # A repair at 120 may precede a longer follow-up, never an earlier censor.
        mu=torch.full((9,),80.,requires_grad=True)
        loss,count=self.check_rank([120,121,120,119,122,123,124,125,126],
            [1,1,0,0,0,0,0,0,0],[1,1,1,1,2,1,1,1,1],[13,24,13,13,13,25,12,32,4],mu)
        self.assertEqual(count.tolist(),[1,0,0,0,0,0,0,0,0])
        loss.backward()
        self.assertGreater(float(mu.grad[0]),0.)
        self.assertLess(float(mu.grad[1]),0.)
        self.assertEqual(mu.grad[2:].abs().sum().item(),0.)

    def test_equal_weight_per_repair(self):
        x=torch.tensor([55.,60.,80.])
        loss,count=self.check_rank([10,20,30],[1,1,0],[1]*3,[16]*3,x)
        self.assertEqual(count.tolist(),[2,1,0])
        ref=F.softplus(torch.tensor([-5.,-25.,-20.])/12)
        torch.testing.assert_close(loss,(ref[0]+ref[1]+2*ref[2])/4)

    def test_no_pairs(self):
        mu=torch.tensor([40.,30.],requires_grad=True)
        loss,count=self.check_rank([5,8],[0,1],[1,1],[24,24],mu)
        self.assertEqual(count.sum().item(),0)
        loss.backward()
        self.assertEqual(loss.item(),0.)
        torch.testing.assert_close(mu.grad,torch.zeros_like(mu))

    def test_joint_semantic_path(self):
        from pathlib import Path
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'modulation'))
        from mod22 import Modulation
        torch.manual_seed(33)
        m=Modulation(torch.zeros(1024),False)
        torch.nn.init.normal_(m.affine.weight,std=.01)
        s=torch.randn(2,1024,requires_grad=True)
        h=torch.randn(2,8,256,requires_grad=True)
        delta=m(torch.cat([h,s[:,None].expand(-1,8,-1)],-1))
        mu=120*torch.sigmoid((h+delta).mean((1,2)))
        loss,_=self.check_rank([10,20],[1,0],[1,1],[13,24],mu)
        loss.backward()
        for p in (h,s,m.affine.weight):self.assertGreater(p.grad.norm().item(),0.)


if __name__=='__main__':unittest.main()
