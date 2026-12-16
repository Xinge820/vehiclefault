"""Prediction without labels and within-checkpoint sensitivity to recency."""
from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
import torch

import fit8 as clock
from fit8 import b,HERE,canonicalize
from predict7 import channels

NAMES=['Clock','Start']


class Model:
    def __init__(self,arm,seed):
        if arm not in NAMES:
            raise ValueError(arm)
        self.arm=arm
        self.net=b.dual.b.model(b.D,10)
        self.load(seed,first=True)

    def load(self,seed,first=False):
        root=HERE/'models'/self.arm/f'run{seed}'
        ck=b.dual.checkpoint(root)
        meta=b.dual.record(root)
        assert ck['seed']==seed==meta['seed'] and ck['arm']==self.arm==meta['arm']
        assert ck['epoch']==meta['epoch'] and ck['sha']==meta['sha'] and meta['replay_max']<=1e-6
        if first:
            clock.install(self.net,self.arm,ck['center'].cuda(),ck['scale'].cuda())
        else:
            for key in ('center','scale'):
                torch.testing.assert_close(getattr(self.net.rformer,key+'8').cpu(),ck[key],atol=0,rtol=0)
        self.offset=ck['offset'].cuda()
        b.dual.load(self.net,ck)

    @torch.no_grad()
    def __call__(self,x,extra,valid):
        raw,m=channels(x,extra,valid)
        if ((raw[:,1:,0]<raw[:,:-1,0])&m[:,1:]).any():
            raise ValueError('Expected chronological input')
        S,route,_=b.dual.b.evaluate(self.net,canonicalize(raw,m),self.offset)
        return dict(S=S,route=route,risk120=1-S[:,-1],rmst120=6*(1+2*S[:,:-1].sum(1)+S[:,-1]))


def equal_weights(x):
    valid=x[:,:,0,:]>-90
    dense=x.masked_fill(~valid[:,:,None,:],0)
    return dense,dense.sum(-1)/valid.sum(-1,keepdim=True).clamp_min(1)


def no_decay(layer,h,bias):
    return original(layer,h,bias.masked_fill(torch.isfinite(bias),0.))


original=clock.attend


def check(arm):
    rows=[]
    model=Model(arm,b.SEEDS[0])
    inputs={}
    for key in b.KEYS:
        d=b.block(key,True)
        with np.load(b.BASE/(key+'.npz')) as f:
            np.testing.assert_array_equal(d['id'],f['id'])
            inputs[key]=d,f['x']
    for seed in b.SEEDS:
        if seed!=b.SEEDS[0]:
            model.load(seed)
        for key,(d,extra) in inputs.items():
            path=HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')
            with np.load(path) as f:
                np.testing.assert_array_equal(f['id'],d['id'])
                np.testing.assert_array_equal(f['age'],d['age'])
                S,route=f['S'],f['router']
            for mode in ('intact','local_equal','global_equal','both_equal'):
                local=equal_weights if mode in ('local_equal','both_equal') else clock.summary
                att=no_decay if mode in ('global_equal','both_equal') else original
                with patch.multiple(clock,summary=local,attend=att):
                    pred=model(d['x'],extra,d['valid'])
                if mode=='intact':
                    np.testing.assert_allclose(S,pred['S'],rtol=1e-6,atol=1e-6)
                    np.testing.assert_array_equal(route,pred['route'])
                score=b.a.simple(-pred['rmst120'],d['u'],d['event'])
                ref=b.a.simple(-b.a.areas(S,b.EDGES)[1],d['u'],d['event'])
                if mode=='intact':
                    np.testing.assert_allclose(score,ref,atol=1e-10,rtol=0)
                rows.append(dict(arm=arm,seed=seed,schedule=key,mode=mode,C=score,
                                 delta_C=score-ref,max_curve_change=np.max(np.abs(S-pred['S'])),
                                 mean_curve_change=np.mean(np.abs(S-pred['S']))))
            print('Replayed',arm,seed,key,rows[-4]['max_curve_change'],flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/(arm+'_checks.csv'),index=False)
    print(frame[frame.schedule!='plan'].groupby('mode').mean(numeric_only=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=NAMES,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--seed',type=int,choices=b.SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.check:
        check(args.model)
    elif args.seed is not None and args.input and args.output:
        with np.load(args.input) as f:
            result=Model(args.model,args.seed)(f['x'],f['extra'],f['valid'])
        with args.output.open('xb') as stream:
            np.savez(stream,**result)
    else:
        p.error('Need --check or --seed, --input and --output')
