"""Optional frozen SGS-MoE readout. Inputs are B2 preprocessed prefixes, no labels."""
import argparse
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import torch
from data_b6 import HERE, SEEDS, block
from temporal import pool
from fit_heads import logits, predict
from predict_grid import Forecaster, b


class PoolForecast:
    def __init__(self,seed,net=None):
        self.parent = Forecaster('Combined',seed,net)
        root = HERE/'models/CombinedPool'/f'run{seed}'
        meta = json.loads((root/'verified.json').read_text())
        with np.load(root/'head.npz') as f:
            self.pars = dict(f)
        assert meta['seed']==seed and meta['sha']==str(self.pars['sha'])

    @torch.no_grad()
    def __call__(self,x,valid):
        net = self.parent.net
        forward = net.moe.forward_routed
        reps = []
        masks = []
        def observe(module,args):
            masks.append(args[1].bool())
        def tap(features,probs):
            output = forward(features,probs)
            m = masks.pop()
            reps.append(pool(output.float().reshape(*m.shape,-1),m).cpu())
            return output
        hook = net.register_forward_pre_hook(lambda module,args,kw: observe(module,(args[0],kw['padding_mask'])),
                                             with_kwargs=True)
        try:
            with patch.object(net.moe,'forward_routed',tap):
                parent = self.parent(x,valid)
        finally:
            hook.remove()
        P = self.pars
        X = torch.cat(reps).numpy()
        S = predict(logits(parent['S']),((X-P['mu'])/P['sd']).clip(-5,5),P)
        return dict(S=S,risk120=1-S[:,-1],rmst120=6*(1+2*S[:,:-1].sum(1)+S[:,-1]),route=parent['route'])


def check():
    d = block('plan',True)
    net = b.model(202,10)
    for seed in SEEDS:
        out = PoolForecast(seed,net)(d['x'],d['valid'])
        with np.load(HERE/'predictions/CombinedPool'/f'run{seed}/plan.npz') as f:
            np.testing.assert_array_equal(d['id'],f['id'])
            np.testing.assert_allclose(out['S'],f['S'],rtol=1e-6,atol=1e-6)
            print('Pool replay',seed,float(abs(out['S']-f['S']).max()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    if args.check:
        check()
    elif args.input and args.output and args.seed is not None:
        with np.load(args.input) as f:
            out = PoolForecast(args.seed)(f['x'],f['valid'])
        with args.output.open('xb') as dest:
            np.savez(dest,**out)
    else:
        p.error('Supply --check or --input, --output and --seed')
