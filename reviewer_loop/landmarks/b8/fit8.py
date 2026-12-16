"""Local weighted means, global attention on elapsed time. B7 training untouched."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import sys
import argparse
import math
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b7'))
import fit7 as b
from scania import canonicalize

ARMS = ['Clock']


def summary(x):
    valid = x[:,:,0,:] > -90
    dense = x.masked_fill(~valid[:,:,None,:],0.)
    w = valid * x.new_tensor([1.,2.,4.,8.])
    local = (dense*w[:,:,None,:]).sum(-1)/w.sum(-1,keepdim=True).clamp_min(1)
    return dense,local


def attend(layer,h,bias):
    # The additive bias is a log prior on keys. Explicit SDPA avoids fused
    # inference paths that convert additive masks to boolean padding masks.
    att = layer.self_attn
    B,N,D = h.shape
    qkv = F.linear(layer.norm1(h),att.in_proj_weight,att.in_proj_bias)
    q,k,v = qkv.reshape(B,N,3,att.num_heads,D//att.num_heads).permute(2,0,3,1,4)
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,
                                        dropout_p=att.dropout if layer.training else 0.)
    h = h+layer.dropout1(att.out_proj(y.transpose(1,2).reshape(B,N,D)))
    return h+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))


def encode(self,x,src_key_padding_mask):
    # Canonical patches are right aligned. Each real patch ends at a real row.
    stamp = torch.expm1(x[:,:,0,-1])
    lag = (stamp[:,-1:]-stamp).clamp_min(0)
    decay = x.new_tensor([0.,1/120,1/36,1/12])*math.log(2)
    bias = -lag[:,None,None,:]*decay[None,:,None,None]
    bias = bias.masked_fill(src_key_padding_mask[:,None,None,:],-torch.inf)
    valid = x[:,:,0,:]>=0
    z = b.numeric(x.transpose(-1,-2),valid,self.center8,self.scale8)
    z = z.masked_fill(~valid[...,None],-99).transpose(-1,-2)
    dense,local = summary(z)
    state = self.state_encoder(local)
    h = self.patch_norm(self.patch_proj(dense.transpose(-1,-2).flatten(2)))
    pos = self.pos_embedding(torch.arange(h.size(1),device=h.device))
    h = self.dropout(h+pos)
    for layer in self.dynamic_tf.layers:
        h = attend(layer,h,bias)
    return self.fusion_layer(h,state)


def install(net,arm,center,scale):
    enc = net.rformer
    enc.register_buffer('center8',center,persistent=False)
    enc.register_buffer('scale8',scale,persistent=False)
    enc.forward = MethodType(encode,enc)


def make(name,train,center,scale,initialize):
    net = b.dual.b.model(b.D,10,train['patch'][0] if initialize else None)
    install(net,name,center,scale)
    info = {}
    if initialize:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            info = b.dual.center(net.rformer,*train['patch'])
    return net,info


def train(arms,seeds):
    inputs = b.prepare()
    for seed in seeds:
        for arm in arms:
            with patch.multiple(b,HERE=HERE,SGS=arm,make=make):
                b.run(arm,seed,*inputs)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['Clock'])
    p.add_argument('--seeds',nargs='+',type=int,choices=b.SEEDS,default=b.SEEDS)
    args = p.parse_args()
    train(args.arms,args.seeds)
