"""Compare cumulative channels at all valid readings, restricted to training cars."""
import numpy as np
import pandas as pd
from probe9 import HERE, KEY, TIME, DATA, COLS, select, probe, TRAIN, block


def collect(keys):
    ages = {}
    for k in keys:
        d = block(k)
        ages[k] = pd.Series(d['age'],index=d['id'])
    end = pd.concat(ages.values(),axis=1).max(axis=1)
    chunks = []
    for x in pd.read_csv(DATA/'train_operational_readouts.csv',usecols=[KEY,TIME,*COLS],chunksize=50000):
        chunks.append(x[x[TIME]<=x[KEY].map(end)].copy())
    return ages,pd.concat(chunks,ignore_index=True)


def project(raw,ages,d):
    tail = select(raw,ages).groupby(KEY).tail(32)
    valid = d['valid']
    np.testing.assert_array_equal(tail[KEY],np.repeat(d['id'],valid.sum(1)))
    np.testing.assert_allclose(tail[TIME],np.expm1(d['x'][valid,0]),rtol=0,atol=1e-4)
    np.testing.assert_array_equal(ages.index,d['id'])
    np.testing.assert_array_equal(ages.values,d['age'])
    out = np.zeros((*valid.shape,len(COLS)),dtype='f')
    out[valid] = np.log1p(tail[COLS].fillna(0).to_numpy(dtype='d').clip(0))
    assert np.isfinite(out).all()
    return out


def check():
    ages,raw = collect(TRAIN)
    rows = []
    for k in TRAIN:
        d = block(k,True)
        x = project(raw,ages[k],d)
        m = d['valid']
        age = np.expm1(d['x'][:,:,:1]).clip(1.)
        avg,last = probe.pool(x,m)
        rate,rate_end = probe.pool(np.log1p(np.expm1(x)/age),m)
        active,active_end = probe.pool((x>0).astype('f'),m)
        summary,(base,end,*_) = probe.summaries(k)
        rows.append((d['u'],d['event'],d['id'],np.c_[base,end],avg,last,
                     np.c_[rate,rate_end],np.c_[active,active_end]))
    u,e,ids,x,avg,last,rates,active = map(np.concatenate,zip(*rows))
    groups = dict(B8=x,levels_end=np.c_[x,last],levels_all=np.c_[x,avg,last],
                  levels_avg=np.c_[x,avg],rates_all=np.c_[x,rates],active_all=np.c_[x,active])
    probe.compare(groups,u,e,ids,[len(d[0]) for d in rows],HERE/'window.csv')
    prior = pd.read_csv(HERE/'probe.csv').pivot(index='fold',columns='stat',values='C')
    current = pd.read_csv(HERE/'window.csv').pivot(index='fold',columns='stat',values='C')
    np.testing.assert_allclose(prior.B8,current.B8,atol=1e-8,rtol=0)
    np.testing.assert_allclose(prior.levels,current.levels_end,atol=1.e-4,rtol=0)


if __name__=='__main__':
    check()
