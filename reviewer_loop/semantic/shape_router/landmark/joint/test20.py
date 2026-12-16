"""Synthetic gradient checks, no BGE weights or vehicle data required."""
import unittest
from grad20 import torch,Split,cat,correction
from torch import nn
from step20 import project


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_encoder=nn.Linear(3,4)
        self.global_path=nn.Linear(3,4)
        self.fusion_layer=nn.Linear(4,1)

    def forward(self,x):
        h=self.state_encoder(x)+self.global_path(x)
        gate=torch.sigmoid(self.fusion_layer(h))
        return h*gate,gate


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.rformer=Encoder()
        self.fusion_proj=nn.Linear(4,4)
        self.moe=nn.Module()
        self.moe.backbone=nn.Sequential(nn.Linear(4,5),nn.GELU(),nn.Linear(5,2))

    def forward(self,x):
        seq,a=self.rformer(x)
        h=self.moe.backbone(self.fusion_proj(seq).flatten(0,1))
        return (h.view(len(x),2,2)*a).sum((1,2))+seq.mean((1,2))


class Tests(unittest.TestCase):
    def test_projected_descent(self):
        torch.manual_seed(89)
        for _ in range(100):
            d,t,l=torch.randn(3,20,dtype=torch.double)
            for u in (l,-t,t,torch.zeros_like(l)):
                step=project(d,t,u)
                self.assertGreaterEqual(float(t@step),-1e-10)
                self.assertGreaterEqual(float(u@step),-1e-10)
                self.assertLessEqual(float(step.norm()),float(d.norm())+1e-10)
                torch.testing.assert_close(step,project(step,t,u))

    def test_splits(self):
        torch.manual_seed(17)
        m=Model().double()
        x=torch.randn(15,2,3,dtype=torch.double)
        r=torch.arange(15)%3
        n=5+torch.arange(15)*2
        split=Split(m)
        y=m(x)
        loss=y.square().mean().sqrt()+y.abs().mean()
        loss.backward(retain_graph=True)
        initial=cat([p.grad for p in split.targets])
        stats=split.apply(r,n,False,True)
        torch.testing.assert_close(initial,cat([p.grad for p in split.targets]))
        self.assertLess(max(row['partition_error'] for row in stats),1e-10)
        m.zero_grad()
        y=m(x)
        loss=y.square().mean().sqrt()+y.abs().mean()
        loss.backward(retain_graph=True)
        split.incoming=tuple(y.grad.detach().clone() for y in split.edges)
        split.in_h=split.h.grad.detach().clone()
        mask=r==1
        result=cat(split.part(mask).values())
        dy,=torch.autograd.grad(loss,y,retain_graph=True)
        actual=cat(torch.autograd.grad(y,split.targets,dy*mask,retain_graph=True))
        torch.testing.assert_close(result,actual)
        torch.testing.assert_close(result,cat(split.part(mask).values()))
        split.close()

    def test_no_conflict(self):
        u=torch.tensor([1.,0.])
        v=torch.tensor([0.,1.])
        for t in [u,torch.zeros_like(u)]:
            x,_=correction(2*u,t,v)
            self.assertEqual(float(x.norm()),0.)

    def test_safe_direction(self):
        torch.manual_seed(41)
        for _ in range(100):
            t,l,g=torch.randn(3,16,dtype=torch.double)
            d,a=correction(g,t,l)
            self.assertTrue(0<=a<=1)
            self.assertGreaterEqual(float(d@t),-1e-10)
            self.assertGreaterEqual(float(d@l),-1e-10)
            self.assertLessEqual(float(d.norm()),float(t.norm())+1e-10)
        d,_=correction(-t,t,-t)
        torch.testing.assert_close(d,torch.zeros_like(d))


if __name__=='__main__':unittest.main()
