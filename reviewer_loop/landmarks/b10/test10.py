"""CPU tests for the partial-patch implementation and matched C-index."""
import unittest
import numpy as np
import torch
import coord
import fit8
from scania import canonicalize
from src.modules.rformerEncoder import RFormerEncoder
from score10 import a,crossing


class CoverageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(120)
        torch.set_num_threads(1)
        self.enc = RFormerEncoder(274,32,4,2,4).eval()
        self.enc.center8 = torch.zeros(274)
        self.enc.scale8 = torch.ones(274)
        x = torch.rand(29,32,274)
        x[:,:,0] = torch.log1p(torch.arange(32))
        self.length = torch.arange(4,33)
        valid = torch.arange(32)[None,:]<self.length[:,None]
        self.x,self.m = canonicalize(x,valid)
        self.pad = ~self.m.bool()

    def test_factors(self):
        valid = self.x[:,:,0,:]>=0
        gain,prior = coord.factors(valid,self.pad)
        torch.testing.assert_close(gain.sum(1).squeeze(-1),self.m.sum(1).float())
        self.assertTrue(torch.isneginf(prior[self.pad]).all())
        # A singleton followed by a full patch contributes one fifth of total gain.
        torch.testing.assert_close(gain[1,-2:,0],torch.tensor([.4,1.6]))
        torch.testing.assert_close(prior.exp(),valid.sum(-1).float()/4)
        self.assertTrue((gain[self.pad]==0).all())

    def test_original_and_complete_patches(self):
        before = self.x.clone()
        params = [(k,id(v)) for k,v in self.enc.named_parameters()]
        original = fit8.encode(self.enc,self.x,self.pad)
        coord.install(self.enc,False,False,False,False)
        for old,new in zip(original,self.enc(self.x,self.pad)):
            torch.testing.assert_close(old,new,rtol=0,atol=0)
        coord.install(self.enc)
        use = (self.length[:,None]%4==0)&~self.pad
        for old,new in zip(original,self.enc(self.x,self.pad)):
            torch.testing.assert_close(old[use],new[use],rtol=0,atol=0)
        torch.testing.assert_close(before,self.x,rtol=0,atol=0)
        self.assertEqual(params,[(k,id(v)) for k,v in self.enc.named_parameters()])

    def test_no_leakage_across_local_patches(self):
        coord.install(self.enc)
        x = self.x.clone()
        summary = []
        h = self.enc.state_encoder.register_forward_pre_hook(lambda mod,args:summary.append(args[0]))
        try:
            self.enc(x,self.pad)
            x[:,-1,1:,:] += 1.
            self.enc(x,self.pad)
        finally:
            h.remove()
        torch.testing.assert_close(summary[0][:,:-1],summary[1][:,:-1],rtol=0,atol=0)
        self.assertGreater((summary[0][:,-1]-summary[1][:,-1]).abs().mean(),0.)

    def test_padding_batch_and_gradients(self):
        coord.install(self.enc)
        x = self.x.clone()
        valid = x[:,:,0,:]>=0
        h,alpha = self.enc(x,self.pad)
        x[:,:,1:,:].masked_fill_(~valid[:,:,None,:],10000.)
        v,w = self.enc(x,self.pad)
        for left,right in ((h,v),(alpha,w)):
            torch.testing.assert_close(left,right,atol=0,rtol=0)
        alone = self.enc(x[1:2],self.pad[1:2])[0]
        torch.testing.assert_close(h[1],alone[0],rtol=1e-5,atol=3e-6)
        (h[~self.pad].square().mean()+alpha[~self.pad].mean()).backward()
        for p in (self.enc.patch_proj.weight,self.enc.state_encoder[0].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum(),0.)

    def test_between_group_pairs_are_distinct(self):
        # Each band has one early observed repair and one later censored car.
        u = np.array([2,130,3,130,4,130])
        e = np.array([True,False]*3)
        r = np.array([2,1,4,3,6,5])
        groups = {k:np.arange(6)//2==i for i,k in enumerate(('short','middle','long'))}
        result = crossing(dict(u=u,event=e,bands=groups),(r,None,None))
        self.assertAlmostEqual(result[0]['first_C'],.2)
        self.assertAlmostEqual(a.simple(r[:2],u[:2],e[:2]),1.)
        self.assertAlmostEqual(sum(v['contribution'] for v in result),a.simple(r,u,e))


if __name__=='__main__':
    unittest.main()
