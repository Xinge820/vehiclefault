"""Label-free B6 inference for preprocessed B2 inputs or saved B5 survival curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from data_b6 import HERE, SEEDS
from train_survival import MODELS, curves
from survival_models import summary
from fit_heads import ARMS, predict, logits


def forecast(name,seed,x,valid,device='cuda'):
    if (x.ndim!=3 or x.shape[1:]!=(32,202) or len(x)==0 or valid.shape!=x.shape[:2]
            or valid.dtype!=np.bool_ or valid.sum(1).min()<4 or not np.isfinite(x[valid]).all()
            or not np.array_equal(valid,np.arange(32)<valid.sum(1)[:,None])):
        raise ValueError('Expected chronological B2 inputs with valid rows first and right padding')
    root = HERE/'models'/name/f'run{seed}'
    meta = json.loads((root/'verified.json').read_text())
    ck = torch.load(root/'model.pt',map_location=device,weights_only=True)
    assert ck['model']==name and ck['seed']==seed and ck['epoch']==meta['epoch']
    net = MODELS[name](ck['width']).to(device)
    net.load_state_dict(ck['state'])
    x = torch.as_tensor(x,dtype=torch.float32,device=device)
    m = torch.as_tensor(valid,device=device)
    dynamic = name=='Dynamic-DeepHit'
    mu,sd = ck['scalers']['x' if dynamic else 's']
    if dynamic:
        d = dict(x=((x-mu)/sd).clamp(-5,5).masked_fill(~m[:,:,None],0),m=m)
    else:
        features = torch.cat([summary(i,j) for i,j in zip(x.split(512),m.split(512))])
        d = dict(s=((features-mu)/sd).clamp(-5,5),m=m)
    return curves(net,d,ck['offset'],name=='DeepSurv',dynamic)


def calibrate(parent,seed,S):
    """S is the original parent curve for this seed. Endpoints are 12,24,...,120."""
    if (parent not in ARMS or S.ndim!=2 or S.shape[1]!=10 or not np.isfinite(S).all()
            or not (S[:,-1]>0).all() or not (S[:,0]<1).all() or (np.diff(S,axis=1)>=0).any()):
        raise ValueError('Need unrounded, strictly decreasing B5 probabilities in (0,1)')
    root = HERE/'models'/(parent+'Cal')/f'run{seed}'
    meta = json.loads((root/'verified.json').read_text())
    with np.load(root/'head.npz') as f:
        assert meta['parent']==parent and meta['seed']==seed and meta['sha']==str(f['sha'])
        return predict(logits(S),np.empty((len(S),0)),dict(f))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name',choices=list(MODELS)+[arm+'Cal' for arm in ARMS])
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('inputs',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = p.parse_args()
    with np.load(args.inputs) as f:
        if args.name in MODELS:
            S = forecast(args.name,args.seed,f['x'],f['valid'],args.device)
        else:
            S = calibrate(args.name[:-3],args.seed,f['S'])
    with args.output.open('xb') as out:
        np.savez(out,S=S,risk120=1-S[:,-1],rmst120=6*(1+2*S[:,:-1].sum(1)+S[:,-1]))
