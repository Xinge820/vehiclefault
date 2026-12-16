"""Label-free forecasts with one averaged B9 network at a time."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from fit9 import b, BASE, HERE
import predict7
import predict8


class Model:
    def __init__(self, arm, seed):
        if arm not in BASE or seed not in b.SEEDS:
            raise ValueError((arm,seed))
        self.arm = arm
        self.load(seed)

    def load(self, seed):
        if self.arm=='Dual9':
            with patch.multiple(predict8, HERE=HERE, NAMES=['Dual9']):
                if hasattr(self,'net'):
                    self.net.load(seed)
                else:
                    self.net = predict8.Model(self.arm,seed)
        else:
            with patch.multiple(predict7, HERE=HERE, TIMES='Times9'):
                self.net = predict7.Model(self.arm,seed)

    def __call__(self, x, extra, valid):
        if self.arm=='Dual9':
            return self.net(x,extra,valid)
        with patch.object(predict7,'TIMES','Times9'):
            return self.net(x,extra,valid)


def check():
    inputs = {}
    for key in b.KEYS:
        d = b.block(key,True)
        with np.load(b.BASE/(key+'.npz')) as f:
            for attr in ('id','age'):
                np.testing.assert_array_equal(f[attr],d[attr])
            inputs[key] = (d,f['x'])
    rows = []
    for arm in BASE:
        model = Model(arm,b.SEEDS[0])
        for seed in b.SEEDS:
            if seed!=b.SEEDS[0]:
                model.load(seed)
            for key,(d,extra) in inputs.items():
                pred = model(d['x'],extra,d['valid'])
                with np.load(HERE/'predictions'/arm/f'run{seed}'/(key+'.npz')) as f:
                    for attr in ('id','age'):
                        np.testing.assert_array_equal(f[attr],d[attr])
                    S = f['S']
                    np.testing.assert_allclose(pred['S'],S,atol=1e-6,rtol=0)
                    if arm=='Dual9':
                        np.testing.assert_array_equal(f['router'],pred['route'])
                    mu = b.a.areas(S,b.EDGES)[1]
                    np.testing.assert_allclose(mu,pred['rmst120'],atol=1.2e-4,rtol=0)
                    rows.append(dict(arm=arm,seed=seed,schedule=key,n=len(S),
                                     max_curve_diff=np.abs(S-pred['S']).max(),
                                     max_RMST_diff=np.abs(mu-pred['rmst120']).max()))
                    print(rows[-1],flush=True)
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(HERE/'replay.csv',index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model',choices=BASE)
    p.add_argument('--seed',type=int,choices=b.SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    if args.check:
        check()
    elif args.model and args.seed is not None and args.input and args.output:
        with np.load(args.input) as f:
            pred = Model(args.model,args.seed)(f['x'],f['extra'],f['valid'])
        with args.output.open('xb') as dest:
            np.savez(dest,**pred)
    else:
        p.error('Supply --check or --model, --seed, --input and --output')
