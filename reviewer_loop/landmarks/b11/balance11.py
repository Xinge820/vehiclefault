"""Label-free, train-only branch sensitivity on B10. No other paths changed."""
import numpy as np
import pandas as pd
import torch
from fit11 import HERE,B10,SEEDS
import inspect10 as inspect
import coord


def drop_middle(m):
    out=m.clone()
    n=m.sum(1)
    rows=torch.where(n>4)[0]
    out[rows,(n[rows]-1)//2]=False
    return out


def factors(x,y):
    before=x.double()
    change=(before-y).square().mean((1,2)).sqrt()
    scale=(before-before.mean(1,keepdim=True)).square().mean((1,2)).sqrt()
    delta=change/scale
    gain=2*delta.flip(0)/delta.sum()
    assert torch.isfinite(gain).all() and gain.min()>0
    return change,scale,delta,gain


def encoder(seed):
    ck=inspect.b.dual.checkpoint(B10/'models/Coord'/f'run{seed}')
    enc=inspect.RFormerEncoder(274,256,4,2,4)
    state={k.removeprefix('rformer.'):v for k,v in ck['state'].items() if k.startswith('rformer.')}
    if state['pos_embedding.weight'].shape!=enc.pos_embedding.weight.shape:
        enc.pos_embedding=torch.nn.Embedding.from_pretrained(state['pos_embedding.weight'])
    enc.load_state_dict(state)
    enc.register_buffer('center8',ck['center'])
    enc.register_buffer('scale8',ck['scale'])
    coord.install(enc)
    return enc.eval()


@torch.no_grad()
def run():
    x,valid=inspect.inputs('train0')
    eligible=valid.sum(1)>4
    x,valid=x[eligible],valid[eligible]
    n=valid.sum(1)
    rows=[]
    for seed in SEEDS:
        net=encoder(seed)
        old,new=[],[]
        for z,m in zip(x.split(128),valid.split(128)):
            old.append(inspect.branch(net,*inspect.canonicalize(z,m)))
            new.append(inspect.branch(net,*inspect.canonicalize(z,drop_middle(m))))
        old,new=torch.cat(old,1),torch.cat(new,1)
        for band,group in [('all',n>4),('short',n<=12),('middle',(n>12)&(n<=24)),('long',n>24)]:
            change,scale,delta,gain=factors(old[:,group],new[:,group])
            rows.append(dict(seed=seed,band=band,n=int(group.sum()),g_change=float(change[0]),
                             l_change=float(change[1]),g_scale=float(scale[0]),l_scale=float(scale[1]),
                             dG=float(delta[0]),dL=float(delta[1]),global_gain=float(gain[0]),
                             local_gain=float(gain[1])))
        print(seed,rows[-4],flush=True)
    pd.DataFrame(rows).to_csv(HERE/'balance.csv',index=False)


if __name__=='__main__':
    run()
