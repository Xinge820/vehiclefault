"""Coverage-aware handling of a partially observed Global/Local patch."""
import math
from types import MethodType
import torch
from fit10 import b
import fit8


def views(z,valid,fill):
    dense,local = fit8.summary(z)
    if fill:
        # No value is written into raw measurements, the Local view or the Teacher.
        dense = torch.where(valid[:,:,None,:],dense,local.unsqueeze(-1))
    return dense,local


def factors(valid,mask):
    count = valid.sum(-1).float().masked_fill(mask,0.)
    # The oldest patch can be partial. Average scale remains one over real tokens.
    mean = count.sum(1,keepdim=True)/(~mask).sum(1,keepdim=True).clamp_min(1)
    return (count/mean.clamp_min(1.)).unsqueeze(-1), (count/valid.size(-1)).log()


def encode(self,x,src_key_padding_mask):
    valid = x[:,:,0,:]>=0
    z = b.numeric(x.transpose(-1,-2),valid,self.center8,self.scale8)
    z = z.masked_fill(~valid[...,None],-99).transpose(-1,-2)
    dense,local = views(z,valid,self.fill_partial)
    gain,prior = factors(valid,src_key_padding_mask)
    state = self.state_encoder(local)
    h = self.patch_norm(self.patch_proj(dense.transpose(-1,-2).flatten(2)))
    pos = self.pos_embedding(torch.arange(h.size(1),device=h.device))
    h = self.dropout(h+pos)
    stamp = torch.expm1(x[:,:,0,-1])
    lag = (stamp[:,-1:]-stamp).clamp_min(0)
    decay = x.new_tensor([0.,1/120,1/36,1/12])*math.log(2)
    bias = -lag[:,None,None,:]*decay[None,:,None,None]
    if self.key_prior:
        bias = bias+prior[:,None,None,:]
    bias = bias.masked_fill(src_key_padding_mask[:,None,None,:],-torch.inf)
    for layer in self.dynamic_tf.layers:
        h = fit8.attend(layer,h,bias)
    if self.scale_global:
        h = h*gain
    if self.scale_local:
        state = state*gain
    return self.fusion_layer(h,state)


def install(enc,fill=False,prior=True,global_gain=True,local_gain=True):
    enc.fill_partial = fill
    enc.key_prior = prior
    enc.scale_global = global_gain
    enc.scale_local = local_gain
    enc.forward = MethodType(encode,enc)
