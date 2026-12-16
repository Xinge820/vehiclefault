"""Vehicle-conditioned residual at the existing concatenation projection."""
import torch
from torch import nn
import torch.nn.functional as F


class Modulation(nn.Module):
    def __init__(self,mean,gated):
        super().__init__()
        self.register_buffer('mean',mean.detach().float().reshape(1024))
        self.affine=nn.Linear(1024,512)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        self.gate=nn.Linear(1280,1) if gated else None

    def parts(self,x):
        h=x[:,:,:256].float()
        c=F.normalize(x[:,0,256:].float()-self.mean,dim=-1,eps=1e-6)*32.
        scale,bias=self.affine(c).float().chunk(2,-1)
        delta=h*scale[:,None]+bias[:,None]
        if self.gate is None:
            return delta,torch.ones_like(h[:,:,:1])
        context=torch.cat([F.layer_norm(h,(256,)),c[:,None].expand(-1,h.size(1),-1)],-1)
        g=2*self.gate(context).float().sigmoid()
        return delta*g,g

    def forward(self,x):
        return self.parts(x)[0]


def attach(net,mean,arm):
    if arm not in ('FiLM','Gate'):raise ValueError(arm)
    net.modulation=Modulation(mean,arm=='Gate').to(next(net.parameters()).device)
    def add(module,args,out):
        return out+net.modulation(args[0]).to(out.dtype)
    return net.fusion_proj.register_forward_hook(add)


def detach(net,handle):
    handle.remove()
    del net.modulation
