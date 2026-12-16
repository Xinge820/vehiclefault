"""On identical validation windows evaluate the attention each trained Global stream learned."""
from pathlib import Path
import sys
import argparse
import torch
import pandas as pd
import numpy as np
from dual_scores import HERE,DATA,folder,ARMS
sys.path.insert(0,str(HERE.parents[3]/'src/models/modules'))
from rformerEncoder import RFormerEncoder


@torch.no_grad()
def run(arms,seeds,write):
    torch.backends.mha.set_fastpath_enabled(False)
    with np.load(DATA) as d:
        n=torch.from_numpy(d['val_valid'].sum(1))
        ix=torch.arange(32)[None,:]+n[:,None]-32
        x=torch.from_numpy(d['val_x'])[torch.arange(len(n))[:,None],ix.clamp(min=0)]
    x=x.masked_fill((ix<0).unsqueeze(-1),-99.).reshape(len(n),8,4,-1).transpose(2,3).contiguous()
    valid=(ix>=0).reshape(len(n),8,4).any(-1)
    count=valid.sum(1)
    use=count>=4
    assert use.sum()==2389
    x=x[use]
    valid=valid[use]
    count=count[use]
    span=(torch.arange(8)[:,None]-torch.arange(8)).abs()
    uniform=valid[:,None,None,:]/count[:,None,None,None]
    def summary(t):
        return ((t*valid[:,None,:]).sum(-1)/count[:,None]).mean(0)
    rows=[]
    for arm in arms:
        for seed in seeds:
            where=folder(arm,seed)
            assert (where/'verified.json').is_file()
            ck=torch.load(where/'model.pt',map_location='cpu',weights_only=True)
            enc=RFormerEncoder(202,256,4,2,4).eval()
            enc.load_state_dict({k[8:]:v for k,v in ck['state'].items() if k.startswith('rformer.')})
            weights=[]
            def capture(module,args,kw):
                kw.update(need_weights=True,average_attn_weights=False)
                return args,kw
            for layer in enc.dynamic_tf.layers:
                layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True)
                layer.self_attn.register_forward_hook(lambda mod,args,o:weights.append(o[1]))
            # The cross-patch branch is independent of Local until fusion.
            enc(x,~valid)
            assert len(weights)==2
            for layer,w in enumerate(weights,1):
                torch.testing.assert_close(w.sum(-1),torch.ones_like(w.sum(-1)))
                assert (w*~valid[:,None,None,:]).abs().max()==0
                metrics=dict(self_mass=summary(w.diagonal(dim1=-2,dim2=-1)),
                      far_mass=summary((w*(span>=2)).sum(-1)),
                      distance=summary((w*span).sum(-1)),
                      total_variation=summary((w-uniform).abs().sum(-1)/2),
                      entropy_ratio=summary(-(w*w.clamp_min(1e-30).log()).sum(-1)/count[:,None,None].log()))
                for h in range(4):
                    rows.append(dict(arm=arm,seed=seed,layer=layer,head=h+1,
                                     **{k:float(t[h]) for k,t in metrics.items()}))
    df=pd.DataFrame(rows)
    result=df.groupby(['arm','layer'],sort=False).mean().drop(columns=['seed','head'])
    if 'Base' in arms and len(seeds)==3:
        ref=pd.read_csv(HERE.parent/'attention.csv')
        np.testing.assert_allclose(result.loc['Base','far_mass'],ref[ref.region=='far'].weight,atol=1e-6)
    print(result.to_string())
    print('Reference far',float(summary((uniform*(span>=2)).sum(-1)).item()))
    if write:
        dest=HERE/'reports'
        dest.mkdir(exist_ok=True)
        df.to_csv(dest/'heads.csv',index=False)
        result.to_csv(dest/'attention.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',nargs='+',default=ARMS)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,1,2])
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    run(args.arms,args.seeds,args.save)
