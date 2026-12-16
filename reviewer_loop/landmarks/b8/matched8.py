"""Additional baseline. Give TimesNet the same shared initial hazard direction."""
from unittest.mock import patch
import torch
from fit8 import b,HERE
import predict7

ARM='TimesStart'


def make(name,train,center,scale,initialize):
    assert name==ARM
    net=b.ts.model(b.D)
    if initialize:
        with torch.no_grad():
            layer=net.backbone.projection
            assert layer.out_features==10
            common=layer.weight.mean(0)
            common.mul_(layer.weight.norm(dim=1).mean()/common.norm())
            layer.weight.copy_(common[None,:].expand_as(layer.weight))
            layer.bias.zero_()
    return net,{}


if __name__=='__main__':
    inputs=b.prepare()
    for seed in b.SEEDS:
        with patch.multiple(b,HERE=HERE,TIMES=ARM,make=make):
            b.run(ARM,seed,*inputs)
        torch.cuda.empty_cache()
    del inputs
    with patch.multiple(predict7,HERE=HERE,TIMES=ARM):
        predict7.check([ARM])
