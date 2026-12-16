"""Fast invariance tests on cached development features. No GPU or additional training."""
import torch
from torch import nn
import numpy as np
import pandas as pd
from fit import configure,carry,cache_inputs,DATA,use_patch_means
from patch_local import patch_statistics
from src.modules.rformerEncoder import RFormerEncoder

def new_net():
    obj=nn.Module()
    obj.rformer=RFormerEncoder(202,256,4,2,4)
    return obj

def run():
    torch.manual_seed(42)
    test=configure(new_net(),'LA',42).eval()
    assert all(layer.self_attn.dropout==.2 and layer.dropout.p==.1
               for layer in test.rformer.dynamic_tf.layers)
    with np.load(DATA) as data:
        values=cache_inputs(data)
        for part in ('train','val'):
            x=torch.from_numpy(data[part+'_x'])
            n=torch.from_numpy(data[part+'_valid'].sum(1))
            ix=torch.arange(32)[None,:]+n[:,None]-32
            x=x[torch.arange(len(x))[:,None],ix.clamp(min=0)]
            x=x.masked_fill((ix<0).unsqueeze(-1),-99.).view(len(x),8,4,-1).transpose(2,3).contiguous()
            m=(ix>=0).view(len(x),8,4).any(2)
            z=values[part]
            packed,mask=carry((x,m),z)
            perm=torch.randperm(len(z))
            assert torch.equal(x[perm],packed[perm,:,:202])
            torch.testing.assert_close(packed[perm,:,202:].reshape(-1,8,8),z[perm],rtol=0,atol=0)
            assert torch.equal(mask,m)
            print('PASS shuffled rows and original 202 inputs',part,len(x))
        x=x[:64];m=m[:64];z=z[:64]
    outputs=[]
    hook=test.rformer.fusion_layer.register_forward_pre_hook(
        lambda mod,args: outputs.append(tuple(v.detach().clone() for v in args)))
    test.rformer(x,~m)
    with use_patch_means(test.rformer,z,True):
        test.rformer(x,~m)
    altered=x.clone()
    altered[:,:-1,3,:]+=2.
    altered[:,-1,1:99,0]+=5.
    altered[:,-1,-8:,0]+=9.
    altered[:,-1,-16:-8,:]+=3.
    with use_patch_means(test.rformer,z,True):
        test.rformer(altered,~m)
    test.rformer(x,~m)
    hook.remove()
    torch.testing.assert_close(outputs[0][0],outputs[1][0],rtol=0,atol=0)
    assert not torch.equal(outputs[0][1],outputs[1][1])
    torch.testing.assert_close(outputs[1][1][:,-1],outputs[2][1][:,-1],rtol=0,atol=0)
    torch.testing.assert_close(outputs[0][1],outputs[-1][1],rtol=0,atol=0)
    print('PASS Global inputs, Local boundary isolation, automatic hook cleanup')
    raw=np.arange(4*4*8,dtype='f').reshape(4,4,8)
    raw[1,2,0]=np.nan
    valid=np.arange(4)[None,:]>=np.arange(4)[:,None]
    raw[~valid]=np.nan
    z=patch_statistics(raw,valid)
    for r in range(4):
        arr=raw[r,r:]
        frame=pd.DataFrame(np.log1p(np.nan_to_num(arr,nan=0.)))
        roll=frame.rolling(20,min_periods=1)
        expected=((frame-roll.mean())/(roll.std()+1e-8)).bfill().fillna(0).to_numpy()
        expected[np.isnan(arr)]=0.
        np.testing.assert_allclose(z[r,r:],expected,rtol=1e-5,atol=1e-6)
    print('PASS 1–4 valid readouts, missing counters, original rolling rule on individual patches')
    drop=configure(new_net(),'D',42)
    g=torch.ones(4096,2,256);l=torch.ones_like(g)
    seen=[]
    drop.rformer.fusion_layer.gate_net.register_forward_pre_hook(lambda mod,args:seen.append(args[0]))
    with torch.no_grad():
        drop.train().rformer.fusion_layer(g,l)
        drop.eval().rformer.fusion_layer(g,l)
    dropped=(seen[0][:,:,0]==0)
    assert dropped[:,0].equal(dropped[:,1]) and 0.07<dropped.float().mean()<.13
    assert (seen[0][:,:,256:]==1).all() and (seen[1]==1).all()
    print('PASS train-only per-vehicle Global dropout, both branches retained during inference')

if __name__=='__main__':run()
