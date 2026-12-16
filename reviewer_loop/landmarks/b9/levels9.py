"""A paired B8 input diagnostic, independent of weight averaging."""
import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from fit9 import HERE, PREV, start8, matched8, b
from window9 import collect, project, COLS

EXTRA = HERE/'levels'
DUAL = 'DualLevels'
TIMES = 'TimesLevels'
WIDTH = 274+len(COLS)


def prepare():
    sha = b.old.check()
    EXTRA.mkdir(exist_ok=True)
    ages,raw = collect(b.TRAIN+b.KEYS)
    for key in b.TRAIN+b.KEYS:
        d = b.block(key,True)
        m = d['valid']
        levels = project(raw,ages[key],d)
        if key=='train0':
            mu = levels[m].mean(0,dtype='d').astype('f')
            sd = levels[m].std(0,dtype='d').clip(.05).astype('f')
            np.savez(EXTRA/'scale.npz',mean=mu,scale=sd,names=COLS)
            ids = ages[key].iloc[:32]
            sample = raw[raw.vehicle_id.isin(ids.index)]
            extra = sample.groupby('vehicle_id').tail(1).copy()
            extra['time_step'] = extra.vehicle_id.map(ids)+1.
            extra[COLS] = 1.e10
            import pandas as pd
            changed = pd.concat([sample,extra]).sample(frac=1,random_state=42)
            small = {k:v[:len(ids)] for k,v in d.items()}
            np.testing.assert_array_equal(levels[:len(ids)],project(changed,ids,small))
        levels = ((levels-mu)/sd).clip(-4,4)
        levels[~m] = 0.
        with np.load(b.BASE/(key+'.npz')) as f:
            assert str(f['sha'])==sha
            for col in ['id','age']:
                np.testing.assert_array_equal(d[col],f[col])
            x = np.concatenate([f['x'],levels],axis=-1)
        target = EXTRA/(key+'.npz')
        if target.exists():
            with np.load(target) as old:
                np.testing.assert_array_equal(x,old['x'])
        else:
            np.savez(target,x=x,id=d['id'],age=d['age'],sha=sha)
        print('Input check',key,x.shape,flush=True)


def make(arm,*args):
    if arm==DUAL:
        return start8.make('Start',*args)
    assert arm==TIMES
    return matched8.make('TimesStart',*args)


def train(seeds):
    with patch.multiple(b,HERE=HERE,D=WIDTH,BASE=EXTRA,SGS=DUAL,TIMES=TIMES,make=make):
        inputs = b.prepare()
        for seed in seeds:
            for arm,ref in [(DUAL,'Start'),(TIMES,'TimesStart')]:
                b.run(arm,seed,*inputs)
                path = Path('models')/arm/f'run{seed}'
                meta = b.dual.record(HERE/path)
                old = b.dual.record(PREV/'models'/ref/path.name)
                assert meta['sha']==old['sha'] and meta['regression_weight']==old['regression_weight']
                n = min(len(meta['orders']),len(old['orders']))
                assert n>=6 and meta['orders'][:n]==old['orders'][:n]
                torch.cuda.empty_cache()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,choices=b.SEEDS)
    args = p.parse_args()
    if args.prepare:
        prepare()
    if args.seeds:
        train(args.seeds)
    if not (args.prepare or args.seeds):
        p.error('Use --prepare or --seeds')
