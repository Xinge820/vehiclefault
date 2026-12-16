import unittest
import torch
from torch import nn
from mod22 import Modulation,attach,detach


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.h=torch.randn(5,8,256,requires_grad=True)
        self.s=torch.randn(5,1024,requires_grad=True)
        self.x=torch.cat([self.h,self.s[:,None,:].expand(-1,8,-1)],-1)

    def test_neutral_start_and_teardown(self):
        net=nn.Module()
        net.fusion_proj=nn.Linear(1280,256)
        y=net.fusion_proj(self.x)
        for arm in ['FiLM','Gate']:
            hook=attach(net,self.s.mean(0),arm)
            actual=net.fusion_proj(self.x)
            self.assertTrue(torch.equal(y,actual))
            actual.sum().backward(retain_graph=True)
            self.assertGreater(float(net.modulation.affine.weight.grad.norm()),0)
            detach(net,hook)
            self.assertEqual(len(net.state_dict()),2)
            self.assertTrue(torch.equal(y,net.fusion_proj(self.x)))

    def test_joint_gradients_and_permutation(self):
        m=Modulation(torch.zeros(1024),True)
        nn.init.normal_(m.affine.weight,std=.001)
        y,g=m.parts(self.x)
        self.assertTrue(((g>0)&(g<2)).all())
        self.assertTrue((g.std(1)>0).all())
        torch.testing.assert_close(m(self.x.flip(1)),y.flip(1))
        y.square().mean().backward()
        for p in [self.h,self.s,*m.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.norm()),0)

    def test_center_and_channel_action(self):
        m=Modulation(torch.zeros(1024),False)
        with torch.no_grad():
            m.affine.bias[:256].fill_(.25)
            m.affine.bias[256:].fill_(-1.)
        x=torch.cat((self.h,torch.zeros_like(self.x[:,:,256:])),dim=-1)
        torch.testing.assert_close(m(x),self.h*.25-1.)


if __name__=='__main__':unittest.main()
