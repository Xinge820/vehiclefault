"""Measure global attention on B2. Unmodified encoder weights, CPU float32."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]/'src/models/modules'))
from rformerEncoder import RFormerEncoder
B2=ROOT.parents[1]/'landmarks/b2'

@torch.no_grad()
def run():
    d=np.load(B2/'data/development.npz')
    x=torch.from_numpy(d['val_x'])
    n=torch.from_numpy(d['val_valid'].sum(1))
    ix=torch.arange(32)[None,:]+n[:,None]-32
    rows=x[torch.arange(len(x))[:,None],ix.clamp(min=0)].masked_fill((ix<0).unsqueeze(-1),-99.)
    x=rows.reshape(len(n),8,4,-1).transpose(2,3).contiguous()
    valid=(ix>=0).reshape(len(n),8,4).any(-1)
    size=valid.sum(1)
    distances=(torch.arange(8)[:,None]-torch.arange(8)).abs()
    uniform=valid[:,None,None,:]/size[:,None,None,None]
    keep=size>=4
    print('All',len(n),'at least four patches',int(keep.sum()),'one patch',int((size==1).sum()))
    result=[]
    for seed in (42,1,2):
        ck=torch.load(B2/f'fits/H120/run{seed}/model.pt',map_location='cpu',weights_only=True)
        enc=RFormerEncoder(x.size(2),256,4,2,4).eval()
        enc.load_state_dict({k[8:]:v for k,v in ck['state'].items() if k.startswith('rformer.')})
        torch.backends.mha.set_fastpath_enabled(False)
        values=[]
        def capture(module,args,kw):
            kw['need_weights']=True
            kw['average_attn_weights']=False
            return args,kw
        for l in enc.dynamic_tf.layers:
            l.self_attn.register_forward_pre_hook(capture,with_kwargs=True)
            l.self_attn.register_forward_hook(lambda mod,args,o:values.append(o[1]))
        enc(x,~valid)
        assert len(values)==2
        def reduce(t):
            return ((t*valid[:,None,:]).sum(-1)/size[:,None])[keep].mean(0)
        for j,w in enumerate(values,1):
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w.sum(-1)))
            assert (w*~valid[:,None,None,:]).abs().max()==0
            for label,mask in [('self',distances==0),('adjacent',distances==1),('far',distances>=2)]:
                avg=reduce((w*mask).sum(-1))
                ref=reduce((uniform*mask).sum(-1)).item()
                for h,a in enumerate(avg,1):
                    result.append(dict(seed=seed,layer=j,head=h,region=label,weight=float(a),uniform=ref))
    out=pd.DataFrame(result)
    out.to_csv(ROOT/'heads.csv',index=False)
    summary=out.groupby(['layer','region'])[['weight','uniform']].mean()
    summary.to_csv(ROOT/'attention.csv')
    print(summary.to_string())
    print(out[out.region=='far'].pivot(index=['seed','layer'],columns='head',values='weight'))
if __name__=='__main__': run()
