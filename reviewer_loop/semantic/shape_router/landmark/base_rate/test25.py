import unittest
from train25 import torch,optimizer,RATES


class RateTests(unittest.TestCase):
    def test_same_effective_maps(self):
        from recenter25 import decompose
        import numpy as np
        rng=np.random.default_rng(25)
        W,B,A=[rng.normal(size=s)*.02 for s in [(256,10),(3,256,16),(3,16,256)]]
        head,left,right=decompose(W,B,A)
        initial=W+8*B@A@W
        new=head+8*left@right@head
        np.testing.assert_allclose(initial,new,atol=1e-6,rtol=0)
        np.testing.assert_allclose(head,initial.mean(0),atol=1e-6,rtol=0)
        self.assertEqual(left.shape,B.shape)
        self.assertEqual(right.shape,A.shape)

    def test_steps_and_gradient_flow(self):
        for arm,lr in RATES.items():
            torch.manual_seed(25)
            net=torch.nn.Sequential(torch.nn.Linear(8,4),torch.nn.GELU(),torch.nn.Linear(4,1))
            params=list(net.parameters())
            mlp=list(net[0].parameters())
            opt=optimizer(params,mlp,arm)
            self.assertEqual([g['lr'] for g in opt.param_groups],[1e-5,lr])
            before=[p.detach().clone() for p in params]
            x=torch.randn(16,8,requires_grad=True)
            net(x).square().mean().backward()
            self.assertGreater(x.grad.norm().item(),0.)
            self.assertTrue(all(p.grad.norm()>0 for p in params))
            opt.step()
            changed=[not torch.equal(p,q) for p,q in zip(params,before)]
            self.assertEqual(changed,[lr>0,lr>0,True,True])

    def test_order_and_clip_at_reference_rate(self):
        import copy
        from unittest.mock import patch
        torch.manual_seed(13)
        original=torch.nn.Sequential(torch.nn.Linear(4,6),torch.nn.Linear(6,3))
        grouped=copy.deepcopy(original)
        with patch.dict(RATES,Reference=1e-5):
            paired=optimizer(list(grouped.parameters()),list(grouped[0].parameters()),'Reference')
        plain=torch.optim.AdamW(original.parameters(),lr=1e-5,weight_decay=.01)
        for step in range(3):
            x=torch.randn(7,4)
            for model,opt in [(original,plain),(grouped,paired)]:
                opt.zero_grad(set_to_none=True)
                model(x).square().sum().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
        for actual,expected in zip(grouped.parameters(),original.parameters()):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
