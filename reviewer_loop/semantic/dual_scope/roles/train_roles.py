"""B2 branch retraining. Module names/weights stay identical to the original."""
import sys, hashlib, json, argparse
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
B2=HERE.parents[2]/'landmarks/b2'
sys.path.insert(0,str(B2))
import train_b2 as b
ORIGINAL=b.model
SEEDS=(42,1,2)
ARMS=('G','L','Mask')
DATA=B2/'data/development.npz'

def drop_content(content,valid,generator):
    draw=torch.rand(valid.shape,device=content.device,generator=generator)
    hidden=(draw<.15)&valid
    all_hidden=(hidden==valid).all(1,keepdim=True)
    last=valid & (valid.long().flip(1).cumsum(1).flip(1)==1)
    hidden=hidden & ~(all_hidden & last)
    return content.masked_fill(hidden.unsqueeze(-1),0.)

@contextmanager
def setup(net,arm,seed):
    hooks=[]
    enc=net.rformer
    if arm in ('G','L'):
        def isolate(module,args):
            g,l=args
            return (g,torch.zeros_like(l)) if arm=='G' else (torch.zeros_like(g),l)
        hooks.append(enc.fusion_layer.register_forward_pre_hook(isolate))
    elif arm=='Mask':
        rng=torch.Generator(device=next(enc.parameters()).device).manual_seed(83000+seed)
        current={}
        def record(module,args,kwargs):
            if module.training:
                current['valid']=~kwargs['src_key_padding_mask']
        def hide(module,args,out):
            if module.training:
                return drop_content(out,current.pop('valid'),rng)
        hooks.append(enc.register_forward_pre_hook(record,with_kwargs=True))
        # After normalization, immediately before addition of positional embeddings.
        hooks.append(enc.patch_norm.register_forward_hook(hide))
    elif arm!='Base':
        raise ValueError(arm)
    try:
        yield
    finally:
        for hook in hooks: hook.remove()

def run_seed(seed,arms,d,tr,va,sha):
    ref=B2/'fits/H120'/f'run{seed}'
    original=json.loads((ref/'verified.json').read_text())
    assert original['data_sha256']==sha
    torch.manual_seed(seed)
    np.random.seed(seed)
    b.random.seed(seed)
    net=ORIGINAL(202,10,tr[0])
    assert all(not p.requires_grad for p in net.sem_encoder.backbone.parameters())
    init={k:v.detach().clone() for k,v in net.state_dict().items() if not k.startswith('sem_encoder.backbone.')}
    cpu_rng=torch.get_rng_state()
    gpu_rng=torch.cuda.get_rng_state()
    def reset(width,k,train=None):
        assert (width,k)==(202,10)
        net.zero_grad(set_to_none=True)
        missing,extra=net.load_state_dict(init,strict=False)
        assert not extra and all(key.startswith('sem_encoder.backbone.') for key in missing)
        assert b.digest([p for p in net.parameters() if p.requires_grad])==original['initial']
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        return net
    for arm in arms:
        root=HERE/arm
        print('START',arm,seed,flush=True)
        # Restore all non-BGE tensors and RNG before each independent run. AdamW is new each time.
        with setup(net,arm,seed),patch.object(b,'HERE',root),patch.object(b,'model',reset):
            b.run(d,tr,va,'H120',seed,202,sha)
        folder=root/'fits/H120'/f'run{seed}'
        meta=json.loads((folder/'verified.json').read_text())
        n=min(len(meta['orders']),len(original['orders']))
        assert n>=6 and meta['orders'][:n]==original['orders'][:n]
        assert meta['initial']==original['initial'] and meta['seed']==seed
        with np.load(folder/'val.npz') as new,np.load(ref/'val.npz') as old:
            for field in ('id','age','teacher','edges'):
                np.testing.assert_array_equal(new[field],old[field])
        print('PAIRED',arm,seed,'shared steps',n,'replay',meta['replay_max'],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--arms',choices=ARMS,nargs='+',default=ARMS)
    cli.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=cli.parse_args()
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA) as d:
        assert set(d['train_id']).isdisjoint(d['val_id'])
        tr=b.base.cohort(d,'train','V2')
        va=b.base.cohort(d,'val','V2')
        for seed in args.seeds:
            run_seed(seed,args.arms,d,tr,va,sha)
            torch.cuda.empty_cache()
