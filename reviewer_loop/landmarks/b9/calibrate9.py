"""Fit training-only intercepts to the same discrete likelihood risk sets."""
import argparse
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scipy.special import expit,logit
from scipy.optimize import brentq

from predict9 import Model, HERE, BASE, b
from report9 import grid, supplement, family


def logits(S):
    p = 1-S/np.c_[np.ones(len(S)),S[:,:-1]]
    if not np.all((p>0)&(p<1)):
        raise ValueError('Need interior discrete hazards.')
    return logit(p)


def balance(S,t,e):
    z = logits(S)
    edges = b.EDGES
    hit = (np.searchsorted(edges,t)[:,None]==np.arange(len(edges)))&e[:,None]
    at_risk = (t[:,None]>=edges)|hit
    delta = []
    for j,n in enumerate(hit.sum(0)):
        x = z[at_risk[:,j],j]
        if not 0<n<len(x):
            raise ValueError('Intercept is not identified.')
        shift = brentq(lambda a:expit(x+a).sum()-n,-60,60)
        np.testing.assert_allclose(expit(x+shift).sum(),n,atol=1e-7,rtol=0)
        delta.append(shift)
    return np.array(delta),hit.sum(0),at_risk.sum(0)


def adjust(S,delta):
    return np.cumprod(expit(-(logits(S)+delta)),axis=1)


def fit():
    d = b.block('train0',True)
    with np.load(b.BASE/'train0.npz') as f:
        np.testing.assert_array_equal(d['id'],f['id'])
        np.testing.assert_array_equal(d['age'],f['age'])
        extra = f['x']
    records = []
    for arm in BASE:
        model = Model(arm,b.SEEDS[0])
        for seed in b.SEEDS:
            if seed!=b.SEEDS[0]:
                model.load(seed)
            S = model(d['x'],extra,d['valid'])['S']
            delta,events,n = balance(S,d['u'],d['event'])
            print(arm,seed,delta.round(4),flush=True)
            target = HERE/'predictions'/(arm+'Cal')/f'run{seed}'
            target.mkdir(parents=True,exist_ok=True)
            for key in b.KEYS:
                with np.load(HERE/'predictions'/arm/target.name/(key+'.npz')) as f:
                    assert not np.intersect1d(d['id'],f['id']).size
                    np.savez(target/(key+'.npz'),id=f['id'],age=f['age'],S=adjust(f['S'],delta))
            # Compare offline processing with an actual forward pass, shifted offset only.
            offset = model.net.offset
            model.net.offset = offset+torch.as_tensor(delta,device=offset.device,dtype=offset.dtype)
            val = b.block('plan',True)
            with np.load(b.BASE/'plan.npz') as f:
                np.testing.assert_array_equal(val['id'],f['id'])
                pred = model(val['x'],f['x'],val['valid'])['S']
            with np.load(target/'plan.npz') as ref:
                np.testing.assert_array_equal(val['id'],ref['id'])
                np.testing.assert_allclose(pred,ref['S'],atol=1e-6,rtol=0)
                diff = np.abs(pred-ref['S']).max()
            for end,change,count,size in zip(b.EDGES,delta,events,n):
                records.append(dict(arm=arm,seed=seed,end=end,shift=change,events=count,n=size,
                                    replay_max=diff))
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(HERE/'intercepts.csv',index=False)


def report():
    dest = HERE/'calibration'
    draws = {}
    with patch.object(grid,'HERE',HERE),patch.object(supplement,'HERE',HERE):
        _,means,paired = grid.evaluate(['Times9','Dual9','Times9Cal','Dual9Cal'],b.SEEDS,dest,paired_draws=draws)
        supplement.supplemental(dest)
    matched = family(paired,draws,['Dual9Cal'],control='Times9Cal')
    matched.to_csv(dest/'matched.csv',index=False)
    print(means.loc['shift_mean'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fit',action='store_true')
    if p.parse_args().fit:
        fit()
    report()
