"""Exploratory scale-preserving intervention on the original B10 checkpoints."""
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch
from context12 import HERE,B10,B11,SEEDS,KEYS,b
from predict12 import Model


def preserve(g,l,wg,wl):
    x,y=g*wg,l*wl
    a=torch.linalg.vector_norm(g+l,dim=-1,keepdim=True)
    c=torch.linalg.vector_norm(x+y,dim=-1,keepdim=True)
    ok=(a>1.e-8)&(c>1.e-8)
    ratio=a/c.clamp_min(1.e-8)
    return torch.where(ok,x*ratio,g),torch.where(ok,y*ratio,l)


@contextmanager
def balanced(enc,wg,wl):
    def hook(module,args):
        return preserve(*args,wg,wl)
    h=enc.fusion_layer.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


def run():
    table=pd.read_csv(B11/'balance.csv')
    gains=table[table.band=='all'].set_index('seed')
    rows=[]
    inputs={}
    for k in KEYS:
        d=b.block(k,True)
        with np.load(b.BASE/(k+'.npz')) as f:
            for tag in ('id','age'):
                np.testing.assert_array_equal(f[tag],d[tag])
            inputs[k]=d['x'],f['x'],d['valid']
    model=Model(SEEDS[0],'Coord')
    for i in SEEDS:
        if i!=SEEDS[0]:
            model.load(i)
        r=gains.loc[i]
        for k in KEYS:
            with balanced(model.model.base.net.rformer,r.global_gain,r.local_gain):
                pred=model(*inputs[k])
            dest=HERE/'predictions/Norm'/f'run{i}'
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/(k+'.npz')
            with np.load(B10/'predictions/Coord'/f'run{i}'/path.name) as old:
                if path.exists():
                    with np.load(path) as f:
                        np.testing.assert_allclose(f['S'],pred['S'],atol=1.e-6,rtol=0)
                        np.testing.assert_array_equal(f['router'],pred['route'])
                else:
                    np.savez(path,S=pred['S'],router=pred['route'],
                             **{tag:old[tag] for tag in ('age','id','teacher')})
                rows.append(dict(schedule=k,seed=i,global_gain=r.global_gain,local_gain=r.local_gain,
                                 route_changes=int((pred['route']!=old['router']).sum()),
                                 MAD=np.abs(pred['rmst120']-b.a.restricted_mean(old['S'])).mean()))
        print('Norm',i,flush=True)
    dest=HERE/'norm'
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'switch.csv',index=False)


if __name__=='__main__':
    run()
