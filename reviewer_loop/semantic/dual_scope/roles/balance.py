"""Fusion scales on valid patches, with and without common position effects."""
from analyze_roles import HERE,B2,folder
import sys, argparse
import torch
import numpy as np
import pandas as pd
sys.path.insert(0,str(HERE.parents[3]/'src/models/modules'))
from rformerEncoder import RFormerEncoder

@torch.no_grad()
def inspect(arms,seeds,save):
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    with np.load(B2/'data/development.npz') as d:
        m=torch.from_numpy(d['val_valid'])
        n=m.sum(1)
        assert (m==(torch.arange(32)[None,:]<n[:,None])).all()
        ix=torch.arange(32)[None,:]+n[:,None]-32
        x=torch.from_numpy(d['val_x'])[torch.arange(len(n))[:,None],ix.clamp(min=0)]
        x=x.masked_fill((ix<0).unsqueeze(-1),-99.).reshape(len(n),8,4,-1).transpose(2,3).contiguous()
        valid=(ix>=0).reshape(len(n),8,4).any(-1)
    w=valid/valid.sum(1,keepdim=True)
    def center(z):
        mean=(z*w[:,:,None]).sum(0)/w.sum(0)[:,None]
        return z-mean[None,:,:]
    def per_car(z):
        return (z*w).sum(1)
    def rms(z):
        return per_car(z.square().mean(-1)).mean().sqrt().item()
    rows=[]
    for arm in arms:
        for seed in seeds:
            where=folder(arm,seed)
            assert (where/'verified.json').is_file()
            ck=torch.load(where/'model.pt',map_location='cpu',weights_only=True)
            enc=RFormerEncoder(202,256,4,2,4).eval()
            enc.load_state_dict({k[8:]:v for k,v in ck['state'].items() if k.startswith('rformer.')})
            cache=[]
            enc.fusion_layer.register_forward_pre_hook(lambda mod,args:cache.append(args))
            out,alpha=enc(x,~valid)
            g,l=cache[0]
            scale=1+enc.fusion_layer.alpha_proj(alpha)
            torch.testing.assert_close((g+l)*scale,out)
            row=dict(arm=arm,seed=seed,n=len(n),valid_patches=int(valid.sum()))
            for label,a,b in [('input',g,l),('centered',center(g),center(l)),('scaled',g*scale,l*scale)]:
                row[label+'_global']=rms(a)
                row[label+'_local']=rms(b)
                row[label+'_ratio']=rms(a)/rms(b)
                row[label+'_cos']=per_car(torch.nn.functional.cosine_similarity(a,b,dim=2)).mean().item()
            rows.append(row)
    result=pd.DataFrame(rows)
    print(result.round(4).to_string(index=False))
    if save:
        (HERE/'reports').mkdir(exist_ok=True)
        result.to_csv(HERE/'reports/balance.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=['Base','Mask','Init'],default=['Base','Mask','Init'])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,1,2])
    p.add_argument('--save',action='store_true')
    arg=p.parse_args()
    inspect(arg.arms,arg.seeds,arg.save)
