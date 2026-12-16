"""Matched full-model experiments, with the B2 training loop scoped to a new output folder."""
import sys, hashlib, argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
B2=ROOT.parent/'b2'
sys.path.insert(0,str(B2))
import train_b2 as fit
from horizon_loss import horizon_loss

def pair_loss(mu,u,event):
    earlier=(event & (u<=120))[:,None] & (u[:,None]<u[None,:])
    penalty=F.softplus((mu[:,None]-mu[None,:])/12.)
    return (penalty*earlier).sum()/earlier.sum().clamp_min(1)

def ranked(z,u,event,edges):
    parts=horizon_loss(z,u,event,edges)
    class Augmented:
        def objective(self,route):
            return parts.objective(route=route)+.15*pair_loss(parts.capped_time,u,event)
    return Augmented()

def load_data(levels):
    src=B2/'data/development.npz'
    sha=hashlib.sha256(src.read_bytes())
    with np.load(src) as raw:
        data=dict(raw)
    if levels:
        path=ROOT/'extra.npz'
        sha.update(path.read_bytes())
        with np.load(path) as extra:
            for p in ['train','val']:
                for key in ['id','age','valid']:
                    np.testing.assert_array_equal(extra[p+'_'+key],data[p+'_'+key])
                x=data[p+'_x']
                add=extra[p+'_extra']
                assert np.isfinite(add).all() and not add[~data[p+'_valid']].any()
                data[p+'_x']=np.concatenate([x[:,:,:-16],add,x[:,:,-16:]],axis=2)
    return data,sha.hexdigest()

def checks():
    u=torch.tensor([12.,12.,9.,120.,121.,123.])
    ev=torch.tensor([True,False,False,True,True,False])
    m=torch.tensor([80.,100.,100.,90.,105.,115.],requires_grad=True)
    expected=torch.stack([F.softplus((m[i]-m[j])/12.) for i,j in [(0,3),(0,4),(0,5),(3,4),(3,5)]]).mean()
    loss=pair_loss(m,u,ev)
    torch.testing.assert_close(loss,expected)
    g=torch.autograd.grad(loss,m)[0]
    assert g[0]>0 and g[-1]<0 and g[1]==g[2]==0
    empty=pair_loss(m,u,ev & False)
    assert empty==0 and not torch.autograd.grad(empty,m)[0].any()
    print('Pair mask, censored ties, boundaries, empty pairs and gradient direction passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='+',choices=['rank','levels','both'])
    args=parser.parse_args()
    checks()
    for arm in args.arms:
        print('B3',arm)
        data,sha=load_data(arm!='rank')
        tr,va=[fit.base.cohort(data,p,'V2') for p in ('train','val')]
        with patch.object(fit,'HERE',ROOT/arm), patch.object(fit,'horizon_loss',horizon_loss if arm=='levels' else ranked):
            for seed in fit.SEEDS:
                fit.run(data,tr,va,'H120',seed,data['train_x'].shape[-1],sha)
                torch.cuda.empty_cache()
        del tr,va,data
