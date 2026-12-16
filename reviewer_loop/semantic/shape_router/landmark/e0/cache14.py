"""Recover the original B13 trunk once. No target in the forward pass."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from predict13 import Model
from fit13 import b,TRAIN,KEYS,SEEDS,cache_for,adapter
CACHE=HERE/'cache'
OUT=HERE/'reports'


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def source(i):
    return BASE/'models/Parts'/f'run{i}'/'model.pt'


@torch.no_grad()
def extract(model,d,ctx):
    net=model.net
    x,m=d['patch']
    buf=[]
    for p,v,c in zip(x.split(128),m.split(128),ctx.split(128)):
        captured=[]
        def hook(module,args,h):
            captured.append((args[0],h))
        handle=net.moe.backbone.register_forward_hook(hook)
        try:
            out,z=adapter.forward(net,p,v,model.offset,c)
        finally:
            handle.remove()
        assert out['teacher_target'] is None
        [(features,h)]=captured
        w=out['pool_weights']
        r=out['top1'].reshape(-1)
        full=h.reshape(len(p),8,-1)
        pooled=(full.float()*w[:,:,None]).sum(1)
        # Full trunk output enables exact BF16 replay of any updated adapter.
        assert full.dtype==torch.bfloat16
        buf.append(dict(h=full,w=w,r=r,x=pooled,z=z))
    return {j:torch.cat([a[j] for a in buf]) for j in buf[0]}


def run():
    rows,_,_,_,sha=b.prepare()
    cache=cache_for('parts',rows,'cuda')
    for i in SEEDS:
        folder=CACHE/f'run{i}'
        folder.mkdir(parents=True,exist_ok=True)
        meta=folder/'cache.json'
        sig=digest(source(i))
        if meta.exists():
            assert json.loads(meta.read_text())['source']==sig
            continue
        if 'model' not in locals():
            model=Model('Parts',i)
        else:
            model.load(i)
        files={}
        for k in TRAIN+KEYS:
            d=rows[k]
            a=extract(model,d,cache[k]['context'])
            if k in KEYS:
                f=BASE/'forced/Parts'/f'run{i}'/f'{k}.npz'
                with np.load(f) as old:
                    np.testing.assert_array_equal(d['id'],old['id'])
                    np.testing.assert_array_equal(d['age'],old['age'])
                    r=old['router'].reshape(-1)
                    np.testing.assert_array_equal(r,a['r'].cpu().numpy())
                    np.testing.assert_array_equal(old['forced'][np.arange(len(r)),r],a['z'].cpu().numpy())
            file=folder/f'{k}.pt'
            torch.save({**{j:t.cpu() for j,t in a.items()},
                        'ids':torch.from_numpy(d['id']),'age':torch.from_numpy(d['age'])},file)
            files[k]=digest(file)
            print(i,k,len(a['x']),torch.bincount(a['r']).tolist(),flush=True)
        meta.write_text(json.dumps(dict(seed=i,source=sig,data=sha,files=files,code=digest(Path(__file__))),indent=2))


if __name__=='__main__':
    run()
