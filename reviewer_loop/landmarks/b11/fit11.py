"""Paired gain change on B10 and TimesNet. The semantic input stays raw."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
B10=HERE.parent/'b10'
sys.path.insert(0,str(B10))
import fit10
from fit10 import b, SEEDS, source as previous_root
from probe11 import GROUPS

ARMS=('Coord','Times9')
NAMES={'Coord':'Dual11','Times9':'Times11'}
ORIGINAL=fit10.make
NUMERIC=b.numeric


def validate_columns():
    fields=json.loads((HERE.parent/'b3/scaler.json').read_text())['names']
    assert len(fields)==72 and b.D==274
    for key,tag in [('rate','_rate'),('intensity','_per_time')]:
        assert len(GROUPS[key])==14 and all(fields[i-186].endswith(tag) for i in GROUPS[key])


def numeric(x,valid,center,scale):
    y=NUMERIC(x,valid,center,scale)
    y[...,189:230:3].mul_(2.)
    y[...,190:230:3].mul_(.5)
    y[...,-16:].mul_(.5)
    return y


def make(arm,*args):
    # Match B10's initialization, including the data-dependent branch calibration.
    with patch.object(b,'numeric',NUMERIC):
        return ORIGINAL(arm,*args)


def old(arm,seed):
    # fit10.HERE is redirected while fitting. Bind the reference location explicitly.
    base=fit10.OLD if arm in fit10.CONTROLS and seed in fit10.FIRST else B10
    return b.dual.record(base/'models'/arm/f'run{seed}')


def verify(arm,seed):
    ref=old(arm,seed)
    m=b.dual.record(HERE/'models'/arm/f'run{seed}')
    for key in ('seed','arm','params','sha','regression_weight','init'):
        assert m[key]==ref[key],key
    if 'initial' in ref:
        assert m['initial']==ref['initial']
    n=min(len(m['orders']),len(ref['orders']))
    assert n>=6 and m['orders'][:n]==ref['orders'][:n]
    assert m['epoch']==1+np.argmax(m['history']) and m['replay_max']<=1e-6
    print('Matched',NAMES[arm],seed,n,flush=True)


def train(arms,seeds):
    validate_columns()
    with patch.multiple(b,numeric=numeric,TIMES='Times9'),patch.multiple(
            fit10,HERE=HERE,record=old,make=make):
        data=b.prepare()
        for seed in seeds:
            for arm in arms:
                fit10.fit(arm,seed,*data)
                verify(arm,seed)
                torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=p.parse_args()
    train(args.arms,args.seeds)
