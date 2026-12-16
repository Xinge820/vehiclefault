"""Clock + initialization only. No auxiliary model or labels used for initialization."""
import torch
import argparse
from unittest.mock import patch
import fit8 as clock
from fit8 import b,HERE


@torch.no_grad()
def initialize(net,train,center,scale):
    # Treat each training car equally, then each valid patch equally.
    sums=[]
    for raw,mask in zip(*[v.split(256) for v in train['patch']]):
        valid=raw[:,:,0,:]>=0
        x=b.numeric(raw.transpose(-1,-2),valid,center,scale)
        _,local=clock.summary(x.masked_fill(~valid[...,None],-99).transpose(-1,-2))
        p=local.double()
        w=mask.double()/mask.sum(1,keepdim=True)
        sums.append(torch.stack([(v*w[:,:,None]).sum((0,1)) for v in (p,p.square())]))
    mu,second=torch.stack(sums).sum(0)/len(train['patch'][0])
    sd=(second-mu.square()).clamp_min(0).sqrt().clamp(.25,2)
    linear=net.rformer.state_encoder[0]
    linear.weight.div_(sd.float())
    linear.bias.copy_(-(linear.weight.double()@mu).float())
    # The original bin-specific log-odds offset is applied separately.
    head=net.head_hazard
    common=head.weight.mean(0)
    common.mul_(head.weight.norm(dim=1).mean()/common.norm())
    head.weight.copy_(common[None,:].expand_as(head.weight))
    head.bias.zero_()
    return dict(gain_median=float(sd.reciprocal().median()),at_cap=int((sd==.25).sum()))


def make(name,train,center,scale,initialize_training):
    net=b.dual.b.model(b.D,10,train['patch'][0] if initialize_training else None)
    clock.install(net,name,center,scale)
    info={}
    if initialize_training:
        info=initialize(net,train,center,scale)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            info.update(b.dual.center(net.rformer,*train['patch']))
    return net,info


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,choices=b.SEEDS,default=b.SEEDS)
    inputs=b.prepare()
    for seed in p.parse_args().seeds:
        with patch.multiple(b,HERE=HERE,SGS='Start',make=make):
            b.run('Start',seed,*inputs)
        torch.cuda.empty_cache()
