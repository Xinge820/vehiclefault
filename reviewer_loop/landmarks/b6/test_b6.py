"""Synthetic unit tests without vehicle data, weights or GPU."""
import unittest
import numpy as np
import torch
from sksurv.linear_model.coxph import BreslowEstimator
from survival_models import cox_loss, breslow, summary, pmf_loss, pmf_survival, DynamicDeepHit
from fit_heads import logits, fit, predict
from temporal import pool


class TestSurvival(unittest.TestCase):
    def test_pool_left_and_right_padding(self):
        x = torch.tensor([[[1.],[5.],[50.]],[[50.],[1.],[5.]]])
        m = torch.tensor([[True,True,False],[False,True,True]])
        torch.testing.assert_close(pool(x,m),torch.tensor([[5.,3.,2.,2.]]).repeat(2,1))

    def test_cox_ties(self):
        t = torch.tensor([10.,10.,10.,24.,50.],dtype=torch.double)
        e = torch.tensor([True,True,False,True,False])
        z = torch.arange(1.,6.,dtype=torch.double).log().requires_grad_()
        truth = torch.stack([z[t>=t[i]].logsumexp(0)-z[i] for i in [0,1,3]]).mean()
        torch.testing.assert_close(cox_loss(z,t,e),truth)
        torch.testing.assert_close(cox_loss(z+60,t,e),truth)
        edges = torch.tensor([8.,10.,24.,49.])
        ref = BreslowEstimator().fit(z.detach().numpy(),e.numpy(),t.numpy())
        H = breslow(z.detach(),t,e,edges)
        # Before the first event H0 is zero. The library clamps below its first knot.
        self.assertEqual(H[0].item(),0.)
        np.testing.assert_allclose(H[1:],ref.cum_baseline_hazard_(edges[1:].numpy()))

    def test_tail_and_censoring(self):
        end = torch.arange(12.,121.,12.)
        t = torch.tensor([12.,11.,12.,120.,120.,121.])
        e = torch.tensor([True,False,False,True,False,True])
        z = torch.zeros(6,11,requires_grad=True)
        nll,rank = pmf_loss(z,t,e,end)
        self.assertAlmostEqual(nll.item(),-np.log(np.array([1,11,10,1,1,1])/11).mean(),places=6)
        self.assertAlmostEqual(rank.item(),4/36,places=6)
        (nll+rank).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        np.testing.assert_allclose(pmf_survival(z.detach())[0],np.arange(10,0,-1)/11)

    def test_ranking_uses_earlier_bin(self):
        t = torch.tensor([5.,23.])
        e = torch.tensor([True,False])
        end = torch.tensor([12.,24.])
        z = torch.tensor([[.4,.1,.5],[.2,.6,.2]]).log()
        loss,rank = pmf_loss(z,t,e,end)
        self.assertAlmostEqual(rank.item(),np.exp(-2)/4,places=6)
        self.assertAlmostEqual(loss.item(),-np.log(.4*.8)/2,places=6)

    def test_padding_and_batch(self):
        torch.manual_seed(1)
        x = torch.randn(4,12,6)
        m = torch.arange(12)<torch.tensor([4,5,11,12])[:,None]
        bad = x.clone()
        bad[~m] = 123.
        torch.testing.assert_close(summary(x,m),summary(bad,m))
        net = DynamicDeepHit(6).eval()
        z,aux = net(x,m)
        z2,aux2 = net(bad,m)
        torch.testing.assert_close(z,z2)
        torch.testing.assert_close(aux,aux2)
        torch.testing.assert_close(z[:1],net(x[:1,:4],m[:1,:4])[0])
        (z.sum()+aux).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_head_fit(self):
        rng = np.random.default_rng(1234)
        x = rng.normal(size=(500,15)).astype('f')
        z = -2+rng.normal(size=(500,10))*.05
        S = (1/(1+np.exp(z))).cumprod(1)
        np.testing.assert_allclose(logits(S),z)
        u = rng.uniform(.1,150.,len(x))
        event = rng.random(len(x))<.25
        for linear in [True,False]:
            pars = fit(z,x,u,event,linear)
            out = predict(z,x,pars)
            self.assertTrue((np.diff(out,axis=1)<=0).all())
            self.assertTrue((out[:,-1]>S[:,-1]).mean()>.9)

if __name__=='__main__':
    unittest.main()
