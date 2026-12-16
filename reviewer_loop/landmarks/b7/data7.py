"""Replay the existing 72 B3 channels at every B3 training and B4 validation date."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import json
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'b6'),str(HERE.parent/'b3')]
import data_b6 as old
from features import KEY,TIME,DATA,SENSORS,features,validate
from data_b6 import TRAIN,KEYS,SEEDS,block,a

BASE = HERE/'inputs'


def plan(key):
    d = block(key)
    return pd.Series(d['age'],index=d['id'])


def make(raw,ages,scaler):
    raw = raw.loc[raw[KEY].isin(ages.index)]
    tail,f,names,k = features(raw,ages)
    assert names == scaler['names'] and k == scaler['continuous']
    f[:,:k] = np.clip((f[:,:k]-scaler['mean'])/scaler['scale'],-4,4)
    assert np.isfinite(f).all()
    return tail,f


def main():
    sha = old.check()
    scaler = json.loads((HERE.parent/'b3/scaler.json').read_text())
    dates = pd.concat([plan(k) for k in TRAIN+KEYS],axis=1).max(axis=1)
    chunks = []
    for part in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=[KEY,TIME,*SENSORS],chunksize=60000):
        chunks.append(part[part[TIME]<=part[KEY].map(dates)].copy())
    raw = pd.concat(chunks,ignore_index=True)
    del chunks
    BASE.mkdir(exist_ok=True)
    validate(raw,plan('train0'))
    for key in TRAIN+KEYS:
        d = block(key,True)
        ages = plan(key)
        tail,f = make(raw,ages,scaler)
        m = d['valid']
        np.testing.assert_array_equal(tail[KEY],np.repeat(d['id'],m.sum(1)))
        np.testing.assert_allclose(np.expm1(d['x'][m,0]),tail[TIME],atol=1.e-4)
        assert (tail[TIME]<=tail[KEY].map(ages)).all()
        out = np.zeros((*m.shape,len(scaler['names'])),dtype='f')
        out[m] = f
        if key in ('train0','plan'):
            split = 'train' if key=='train0' else 'val'
            with np.load(HERE.parent/'b3/extra.npz') as ref:
                np.testing.assert_array_equal(d['id'],ref[split+'_id'])
                np.testing.assert_allclose(out,ref[split+'_extra'],rtol=1e-6,atol=1e-6)
        np.savez(BASE/(key+'.npz'),x=out,id=d['id'],age=d['age'],sha=sha)
        print('Verified',key,out.shape,flush=True)

if __name__=='__main__':
    main()
