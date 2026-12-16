"""Measure Global and Local at the actual B9 fusion input on train0 only."""
import numpy as np
import pandas as pd
import torch
from fit10 import HERE, OLD, FIRST, b
import fit8
from scania import canonicalize
from src.modules.rformerEncoder import RFormerEncoder


def encoder(seed):
    ck=b.dual.checkpoint(OLD/'models/Dual9'/f'run{seed}')
    enc=RFormerEncoder(274,256,4,2,4)
    state={k.removeprefix('rformer.'):v for k,v in ck['state'].items() if k.startswith('rformer.')}
    # Infer the positional capacity from the actual checkpoint.
    if state['pos_embedding.weight'].shape!=enc.pos_embedding.weight.shape:
        enc.pos_embedding=torch.nn.Embedding.from_pretrained(state['pos_embedding.weight'])
    enc.load_state_dict(state)
    enc.register_buffer('center8',ck['center'])
    enc.register_buffer('scale8',ck['scale'])
    return enc.eval()


def branch(enc,raw,mask):
    seen=[]
    handle=enc.fusion_layer.register_forward_pre_hook(lambda mod,args:seen.append(args))
    try:
        _,alpha=enc(raw,src_key_padding_mask=~mask.bool()) if hasattr(enc,'fill_partial') else fit8.encode(enc,raw,~mask.bool())
        g,l=seen[0]
        w=alpha.squeeze(-1).masked_fill(~mask.bool(),-torch.inf).softmax(1)
        return torch.stack([torch.einsum('bn,bnd->bd',w,x) for x in (g,l)])
    finally:
        handle.remove()


def inputs(key):
    d=b.block(key,True)
    with np.load(b.BASE/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['id'],d['id'])
        x=np.concatenate([d['x'][:,:,:-16],f['x'],d['x'][:,:,-16:]],axis=2)
    return torch.from_numpy(x),torch.from_numpy(d['valid'])


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    x,valid=inputs('train0')
    n=valid.sum(1)
    rows=[]
    for seed in FIRST:
        enc=encoder(seed)
        old,new=[],[]
        for z,m in zip(x.split(128),valid.split(128)):
            old.append(branch(enc,*canonicalize(z,m)))
            kept=m.clone()
            kept[m.sum(1)>4,0]=False
            new.append(branch(enc,*canonicalize(z,kept)))
        a,c=torch.cat(old,1),torch.cat(new,1)
        for band,group in [('short',(n>4)&(n<=12)),('mid',(n>12)&(n<=24)),('long',n>24)]:
            # A one-row change either removes a whole token or keeps its position intact.
            for boundary in (True,False):
                mask=group&((n%4==1)==boundary)
                g,l=a[:,mask]
                dg,dl=(a-c)[:,mask]
                mag=lambda x:float(x.square().mean().sqrt())
                g,l=g-g.mean(0),l-l.mean(0)
                rows.append(dict(seed=seed,band=band,drop_patch=boundary,n=int(mask.sum()),
                                 g_sd=mag(g),l_sd=mag(l),delta_g=mag(dg),delta_l=mag(dl),
                                 delta_sum=mag(dg+dl),cos=float((g*l).mean())/(mag(g)*mag(l))))
        print('Encoder check',seed,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(HERE/'sensitivity.csv',index=False)
    print(table.groupby(['band','drop_patch']).mean().round(4).to_string())


if __name__=='__main__':
    run()
