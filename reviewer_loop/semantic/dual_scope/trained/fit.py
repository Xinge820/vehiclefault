"""Retrain controlled B2 implementation variants, leaving original modules unchanged."""
from pathlib import Path
import argparse, sys, hashlib, json
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from patch_local import prepare, use_patch_means
from audit import b, B2, a
BASE_FORWARD=b.base.forward
BASE_MODEL=b.model
ARMS=('L','A','LA','D')
SEEDS=(42,1,2)
DATA=B2/'data/development.npz'


def cache_inputs(d):
    file=HERE/'local_means.npz'
    if not file.exists():
        values={part:prepare(d,part).numpy() for part in ('train','val')}
        with (HERE/'local_means.tmp').open('wb') as f:
            np.savez_compressed(f,**values,train_id=d['train_id'],val_id=d['val_id'],
                                sha=hashlib.sha256(DATA.read_bytes()).hexdigest())
        (HERE/'local_means.tmp').replace(file)
    out={}
    with np.load(file) as local:
        assert str(local['sha'])==hashlib.sha256(DATA.read_bytes()).hexdigest()
        for part in ('train','val'):
            np.testing.assert_array_equal(local[part+'_id'],d[part+'_id'])
            assert np.isfinite(local[part]).all()
            out[part]=torch.from_numpy(local[part])
    return out


def configure(net,arm,seed):
    if arm in ('A','LA'):
        for layer in net.rformer.dynamic_tf.layers:
            assert layer.self_attn.dropout==.1
            layer.self_attn.dropout=.2
    if arm=='D':
        # Separate stream so normal dropout and data order keep their original seeds.
        rng=torch.Generator(device=next(net.parameters()).device).manual_seed(90000+seed)
        def drop(module,args):
            if module.training:
                g,l=args
                keep=torch.rand((len(g),1,1),device=g.device,generator=rng)>=.1
                return g*keep,l
        net.rformer.fusion_layer.register_forward_pre_hook(drop)
    return net


def carry(cohort,means):
    # Two temporary storage slots travel with shuffled rows. Split BEFORE the model.
    x,*rest=cohort
    assert means.shape==(len(x),8,8) and x.shape[1:]==(8,202,4)
    packed=torch.cat((x,means.to(x.device).view(len(x),8,2,4)),dim=2)
    return (packed,*rest)


def local_forward(net,name,x,m,offset):
    assert x.shape[2]==204
    raw=x[:,:,:202].contiguous()
    means=x[:,:,202:].reshape(len(x),8,8)
    with use_patch_means(net.rformer,means,exclude_boundary=True):
        return BASE_FORWARD(net,name,raw,m,offset)


def run(arm,seed,d,train,val,sha):
    assert arm in ARMS
    local=arm in ('L','LA')
    ref=B2/'fits/H120'/f'run{seed}'
    baseline=json.loads((ref/'verified.json').read_text())
    assert sha==baseline['data_sha256']
    out=HERE/arm
    def create(width,k,x=None):
        if local and x is not None:
            x=x[:,:,:202].contiguous()
        return configure(BASE_MODEL(width,k,x),arm,seed)
    with patch.object(b,'HERE',out),patch.object(b,'model',create),patch.object(
         b.base,'forward',local_forward if local else BASE_FORWARD):
        b.run(d,train,val,'H120',seed,202,sha)
    folder=out/'fits/H120'/f'run{seed}'
    meta=json.loads((folder/'verified.json').read_text())
    k=min(len(meta['orders']),len(baseline['orders']))
    assert k>0 and meta['orders'][:k]==baseline['orders'][:k]
    assert meta['initial']==baseline['initial'] and meta['width']==202
    with np.load(ref/'val.npz') as old,np.load(folder/'val.npz') as new:
        for key in ('id','age','edges','teacher'):
            np.testing.assert_array_equal(old[key],new[key])
    print('PAIRED',arm,seed,meta['best'],'shared epochs',k,'replay',meta['replay_max'],flush=True)
    torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',choices=ARMS,nargs='+',default=['L','A','LA'])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=p.parse_args()
    sha=hashlib.sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA) as d:
        assert set(d['train_id']).isdisjoint(d['val_id'])
        assert len(d['train_id'])==13708 and len(d['val_id'])==2941
        batches=[b.base.cohort(d,part,'V2') for part in ('train','val')]
        if any(arm in ('L','LA') for arm in args.arms):
            means=cache_inputs(d)
            paired=[carry(c,means[k]) for c,k in zip(batches,('train','val'))]
        for seed in args.seeds:
            for arm in args.arms:
                print('START',arm,seed,flush=True)
                tr,va=paired if arm in ('L','LA') else batches
                run(arm,seed,d,tr,va,sha)
